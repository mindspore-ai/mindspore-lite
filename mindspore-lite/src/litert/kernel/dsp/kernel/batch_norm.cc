/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "src/litert/kernel/dsp/kernel/batch_norm.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/batchnorm_parameter.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BatchNorm;

namespace mindspore::kernel {

namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kMeanIdx = 1;
constexpr size_t kVarianceIdx = 2;
constexpr size_t kOutputIdx = 0;
// The statistics sit on the last dimension and everything before it is folded into one unit axis, so at
// least two dimensions are needed to say which is which.
constexpr size_t kMinRank = 2;
// The device counts the units in an int, so a shape that folds into more than that cannot be described.
constexpr int64_t kMaxUnit = std::numeric_limits<int>::max();
// binary32 as stored: one sign bit, eight exponent bits biased by 127, twenty-three mantissa bits. An
// exponent field of all ones is an infinity or a not-a-number, and an empty magnitude is a zero of either sign.
constexpr uint32_t kFloatSignBitPosition = 31;
constexpr uint32_t kFloatExponentShift = 23;
constexpr uint32_t kFloatExponentField = 0xFF;
constexpr uint32_t kFloatMagnitudeMask = 0x7FFFFFFF;

uint32_t FloatBits(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// True for the epsilon the device may be handed: nothing below zero, and neither an overflow nor a
// not-a-number. The reading is made on the stored bits because this tree is compiled with -ffast-math, which
// turns a finiteness test into a constant and an inverted comparison into the plain one it was written to
// escape. A zero is welcome: the variance keeps the square root away from nothing, and a model that exports
// an epsilon of zero is not asking for anything the CPU path would refuse.
bool IsNonNegativeFinite(float value) {
  const uint32_t bits = FloatBits(value);
  const uint32_t exponent = (bits >> kFloatExponentShift) & kFloatExponentField;
  const bool negative = (bits >> kFloatSignBitPosition) != 0 && (bits & kFloatMagnitudeMask) != 0;
  return !negative && exponent != kFloatExponentField;
}
}  // namespace

const lite::Tensor *BatchNormDSPKernel::Input() const {
  return in_tensors_.size() > kInputIdx ? in_tensors_[kInputIdx] : nullptr;
}

const lite::Tensor *BatchNormDSPKernel::Mean() const {
  return in_tensors_.size() > kMeanIdx ? in_tensors_[kMeanIdx] : nullptr;
}

const lite::Tensor *BatchNormDSPKernel::Variance() const {
  return in_tensors_.size() > kVarianceIdx ? in_tensors_[kVarianceIdx] : nullptr;
}

const lite::Tensor *BatchNormDSPKernel::Output() const {
  return out_tensors_.size() > kOutputIdx ? out_tensors_[kOutputIdx] : nullptr;
}

int BatchNormDSPKernel::Prepare() { return ResolveGeometry(); }

int BatchNormDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int BatchNormDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BatchNorm kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3) {
    MS_LOG(ERROR) << "BatchNorm expects 3 inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "BatchNorm expects 1 output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < INPUT_TENSOR_SIZE_3; ++i) {
    if (in_tensors_[i] == nullptr) {
      MS_LOG(ERROR) << "BatchNorm input " << i << " is null.";
      return RET_ERROR;
    }
  }
  if (Output() == nullptr) {
    MS_LOG(ERROR) << "BatchNorm output tensor is null.";
    return RET_ERROR;
  }
  if (Input()->shape().size() < kMinRank) {
    MS_LOG(ERROR) << "BatchNorm input has rank " << Input()->shape().size() << ", which has no channel axis to "
                  << "normalize over.";
    return RET_ERROR;
  }
  const auto data_type = Input()->data_type();
  if (Mean()->data_type() != data_type || Variance()->data_type() != data_type || Output()->data_type() != data_type) {
    MS_LOG(ERROR) << "BatchNorm needs one dtype for input " << data_type << ", mean " << Mean()->data_type()
                  << ", variance " << Variance()->data_type() << ", output " << Output()->data_type() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchNormDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BatchNormParameter *>(op_parameter_);
  if (!IsNonNegativeFinite(param->epsilon_)) {
    MS_LOG(ERROR) << "BatchNorm epsilon of " << param->epsilon_ << " is negative, an overflow, or not a number.";
    return RET_ERROR;
  }
  const auto &in_shape = Input()->shape();
  const size_t rank = in_shape.size();
  channel_ = in_shape[rank - 1];
  if (channel_ <= 0) {
    MS_LOG(ERROR) << "BatchNorm channel is " << channel_ << ".";
    return RET_ERROR;
  }
  int64_t units = 1;
  for (size_t dim = 0; dim + 1 < rank; ++dim) {
    if (in_shape[dim] <= 0) {
      MS_LOG(ERROR) << "BatchNorm input dimension " << dim << " is " << in_shape[dim] << ".";
      return RET_ERROR;
    }
    // The bound is asked of the product before the multiplication takes it. The dimensions are only checked
    // to be above zero, so a shape built out of extremes could run the signed product past the range it wraps
    // in and come back small enough to walk past a limit tested afterwards.
    if (units > kMaxUnit / in_shape[dim]) {
      MS_LOG(ERROR) << "BatchNorm folds more than " << kMaxUnit
                    << " units into the device, which counts them in an int.";
      return RET_ERROR;
    }
    units *= in_shape[dim];
  }
  unit_ = static_cast<int>(units);
  // Lite reads the last dimension of each statistic tensor and requires it to be the channel count; the
  // element count is the same demand stated without depending on how the graph laid the axis out.
  if (Mean()->ElementsNum() != static_cast<int64_t>(channel_)) {
    MS_LOG(ERROR) << "BatchNorm mean carries " << Mean()->ElementsNum() << " values for " << channel_ << " channels.";
    return RET_ERROR;
  }
  if (Variance()->ElementsNum() != static_cast<int64_t>(channel_)) {
    MS_LOG(ERROR) << "BatchNorm variance carries " << Variance()->ElementsNum() << " values for " << channel_
                  << " channels.";
    return RET_ERROR;
  }
  return CheckOutputShape();
}

int BatchNormDSPKernel::CheckOutputShape() const {
  const auto &out_shape = Output()->shape();
  const auto &in_shape = Input()->shape();
  if (out_shape.size() != in_shape.size()) {
    MS_LOG(ERROR) << "BatchNorm output has rank " << out_shape.size() << " against input rank " << in_shape.size()
                  << ".";
    return RET_ERROR;
  }
  for (size_t dim = 0; dim < in_shape.size(); ++dim) {
    if (out_shape[dim] != in_shape[dim]) {
      MS_LOG(ERROR) << "BatchNorm output dimension " << dim << " is " << out_shape[dim] << " but the input has "
                    << in_shape[dim] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int BatchNormDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BatchNorm DSP allocator is null.";
    return RET_ERROR;
  }
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BatchNormParameter *>(op_parameter_);
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(Input()->data());
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(Output()->data());
  const uint64_t mean_device_ptr = allocator->GetDeviceMemPtr(Mean()->data());
  const uint64_t variance_device_ptr = allocator->GetDeviceMemPtr(Variance()->data());
  const std::array<std::pair<const char *, uint64_t>, 4> pointers = {
    std::make_pair("input", in_device_ptr), std::make_pair("output", out_device_ptr),
    std::make_pair("mean", mean_device_ptr), std::make_pair("variance", variance_device_ptr)};
  const auto missing = std::find_if(pointers.begin(), pointers.end(),
                                    [](const std::pair<const char *, uint64_t> &item) { return item.second == 0; });
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "BatchNorm " << missing->first << " device ptr is null.";
    return RET_ERROR;
  }

  int ret = batch_norm_func(in_device_ptr, out_device_ptr, mean_device_ptr, variance_device_ptr, unit_, channel_,
                            param->epsilon_, static_cast<unsigned int>(core_mask_),
                            static_cast<int>(Input()->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BatchNorm run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BatchNorm, DSPKernelCreator<BatchNormDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BatchNorm, DSPKernelCreator<BatchNormDSPKernel>)
#endif
}  // namespace mindspore::kernel
