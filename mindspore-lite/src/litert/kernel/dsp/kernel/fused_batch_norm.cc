/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include "src/litert/kernel/dsp/kernel/fused_batch_norm.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "armc/include/operator.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/batchnorm_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_FusedBatchNorm;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kScaleIdx = 1;
constexpr size_t kOffsetIdx = 2;
constexpr size_t kMeanIdx = 3;
constexpr size_t kVarianceIdx = 4;
constexpr size_t kOutputIdx = 0;
// The activations come first, then the four vectors the layer was trained with,
// and one result. An inference node carries nothing else.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_5;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// Where the result sits in the pointer array handed to the call: the five operands come first, so the
// output is the slot past them. kOutputIdx indexes out_tensors_, which is a different list.
constexpr size_t kOutputSlot = kInputTensorCount;
constexpr size_t kStatisticTensorCount = 4;
// The statistics sit on the last dimension and everything before it is folded
// into one axis of units, which is how the device walks the buffer.
constexpr size_t kMinRank = 1;
// The device counts the units in an int, so a shape that folds into more than
// that cannot be described to it.
constexpr int64_t kMaxUnit = std::numeric_limits<int>::max();
// The bits an fp32 value is held in, and the mask of everything but its sign.
constexpr uint32_t kSignBit = 0x80000000u;
constexpr uint32_t kNotSignBits = 0x7fffffffu;
// An exponent of all ones: a float carrying it is an infinity or a not-a-number, never a finite value.
constexpr uint32_t kInfinityExponent = 0xffu;
constexpr uint32_t kExponentShift = 23;

bool IsSupportedFusedBatchNormDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}

// True for the epsilon the device may be handed: nothing below zero, and neither
// an overflow nor a not-a-number. The comparison is made on the stored bits
// because this tree is compiled with -ffast-math, which lets a plain test for a
// not-a-number be optimized away; an epsilon of zero is not asking for anything
// the CPU path would refuse.
bool IsNonNegativeFinite(float value) {
  uint32_t bits = 0;
  (void)std::memcpy(&bits, &value, sizeof(bits));
  // A sign bit on its own is a negative zero, which the CPU path accepts, so the magnitude has to be
  // non-zero as well for the value to count as negative.
  const bool negative = (bits & kSignBit) != 0 && (bits & kNotSignBits) != 0;
  return !negative && (bits & kNotSignBits) < (kInfinityExponent << kExponentShift);
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1,
// and DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes
// are final rather than trusted from creation.
int FusedBatchNormDSPKernel::Prepare() { return ResolveGeometry(); }

int FusedBatchNormDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int FusedBatchNormDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "FusedBatchNorm kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "FusedBatchNorm expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "FusedBatchNorm expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx],    in_tensors_[kScaleIdx],
                                                            in_tensors_[kOffsetIdx],   in_tensors_[kMeanIdx],
                                                            in_tensors_[kVarianceIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "FusedBatchNorm tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedFusedBatchNormDtype(data_type)) {
    MS_LOG(ERROR) << "FusedBatchNorm unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one dtype and reads the four vectors with it, so each of
  // them has to arrive in the width the activations are in. A layer whose
  // statistics were kept at full width is served by the CPU instead.
  const std::array<const lite::Tensor *, kStatisticTensorCount> statistics = {
    in_tensors_[kScaleIdx], in_tensors_[kOffsetIdx], in_tensors_[kMeanIdx], in_tensors_[kVarianceIdx]};
  const auto other_width = std::find_if(statistics.begin(), statistics.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (other_width != statistics.end()) {
    MS_LOG(ERROR) << "FusedBatchNorm statistic " << static_cast<size_t>(other_width - statistics.begin()) << " is "
                  << "dtype " << static_cast<int>((*other_width)->data_type()) << " against the activation dtype "
                  << static_cast<int>(data_type) << "; the device reads all of them as one type.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "FusedBatchNorm output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the device writes the result in the width it read the operands with.";
    return RET_ERROR;
  }
  return RET_OK;
}

int FusedBatchNormDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BatchNormParameter *>(op_parameter_);
  // The device normalizes and moves the activations; it keeps no statistics of
  // its own and updates nothing. A training node asks for more than that.
  if (param->is_training_) {
    MS_LOG(ERROR) << "FusedBatchNorm is a training node; the device runs inference only.";
    return RET_ERROR;
  }
  if (!IsNonNegativeFinite(param->epsilon_)) {
    MS_LOG(ERROR) << "FusedBatchNorm epsilon of " << param->epsilon_ << " is negative, an overflow, or not a number.";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (in_shape.size() < kMinRank) {
    MS_LOG(ERROR) << "FusedBatchNorm input has rank " << in_shape.size() << ", which has no channel axis to read.";
    return RET_ERROR;
  }
  // The device counts the channel in an int, so the last dimension is held to that range before it is
  // narrowed, the way the units below are.
  const int64_t last_dim = in_shape[in_shape.size() - 1];
  if (last_dim <= 0 || last_dim > kMaxUnit) {
    MS_LOG(ERROR) << "FusedBatchNorm channel is " << last_dim << ".";
    return RET_ERROR;
  }
  channel_ = static_cast<int>(last_dim);
  int64_t units = 1;
  for (size_t dim = 0; dim + 1 < in_shape.size(); ++dim) {
    if (in_shape[dim] <= 0) {
      MS_LOG(ERROR) << "FusedBatchNorm input dimension " << dim << " is " << in_shape[dim] << ".";
      return RET_ERROR;
    }
    // The product is what the device counts its units with, and it has to stay
    // above zero, so a shape built out of extremes could run the signed product
    // past the range it wraps in.
    if (units > kMaxUnit / in_shape[dim]) {
      MS_LOG(ERROR) << "FusedBatchNorm input folds into more than " << kMaxUnit
                    << " units into the device, which counts them in an int.";
      return RET_ERROR;
    }
    units *= in_shape[dim];
  }
  unit_ = static_cast<int>(units);
  // Every vector carries one value per channel, which is what the device indexes
  // them by.
  const std::array<const lite::Tensor *, kStatisticTensorCount> statistics = {
    in_tensors_[kScaleIdx], in_tensors_[kOffsetIdx], in_tensors_[kMeanIdx], in_tensors_[kVarianceIdx]};
  const auto wrong_length = std::find_if(statistics.begin(), statistics.end(), [this](const lite::Tensor *tensor) {
    return tensor->ElementsNum() != static_cast<int64_t>(channel_);
  });
  if (wrong_length != statistics.end()) {
    MS_LOG(ERROR) << "FusedBatchNorm statistic " << static_cast<size_t>(wrong_length - statistics.begin()) << " holds "
                  << (*wrong_length)->ElementsNum() << " values for " << channel_ << " channels.";
    return RET_ERROR;
  }
  return CheckOutputShape();
}

int FusedBatchNormDSPKernel::CheckOutputShape() const {
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (out_shape.size() != in_shape.size()) {
    MS_LOG(ERROR) << "FusedBatchNorm output has rank " << out_shape.size() << " against input rank " << in_shape.size()
                  << "; normalization keeps the shape.";
    return RET_ERROR;
  }
  for (size_t dim = 0; dim < in_shape.size(); ++dim) {
    if (out_shape[dim] != in_shape[dim]) {
      MS_LOG(ERROR) << "FusedBatchNorm output dimension " << dim << " is " << out_shape[dim] << " but the input has "
                    << in_shape[dim] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int FusedBatchNormDSPKernel::Run() {
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "FusedBatchNorm DSP allocator is null.";
    return RET_ERROR;
  }
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BatchNormParameter *>(op_parameter_);
  const std::array<const lite::Tensor *, kTensorCount> operands = {in_tensors_[kInputIdx],    in_tensors_[kScaleIdx],
                                                                   in_tensors_[kOffsetIdx],   in_tensors_[kMeanIdx],
                                                                   in_tensors_[kVarianceIdx], out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "scale", "offset", "mean", "variance", "output"};
  const std::array<uint64_t, kTensorCount> pointers = {
    allocator->GetDeviceMemPtr(operands[0]->data()), allocator->GetDeviceMemPtr(operands[1]->data()),
    allocator->GetDeviceMemPtr(operands[2]->data()), allocator->GetDeviceMemPtr(operands[3]->data()),
    allocator->GetDeviceMemPtr(operands[4]->data()), allocator->GetDeviceMemPtr(operands[5]->data())};
  const auto absent = std::find_if(operands.begin(), operands.end(),
                                   [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (absent != operands.end()) {
    MS_LOG(ERROR) << "FusedBatchNorm " << names[static_cast<size_t>(absent - operands.begin())] << " data is null.";
    return RET_ERROR;
  }
  const auto missing = std::find_if(pointers.begin(), pointers.end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "FusedBatchNorm " << names[static_cast<size_t>(missing - pointers.begin())]
                  << " device ptr is null.";
    return RET_ERROR;
  }
  const int ret = fused_batch_norm_func(
    pointers[kInputIdx], pointers[kScaleIdx], pointers[kOffsetIdx], pointers[kMeanIdx], pointers[kVarianceIdx],
    pointers[kOutputSlot], channel_, unit_, param->epsilon_, static_cast<unsigned int>(core_mask_),
    static_cast<int>(in_tensors_[kInputIdx]->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "FusedBatchNorm run failed, ret: " << ret << ", channels: " << channel_ << ", units: " << unit_
                  << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_FusedBatchNorm, DSPKernelCreator<FusedBatchNormDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_FusedBatchNorm, DSPKernelCreator<FusedBatchNormDSPKernel>)
#endif

// FT78 carries no width for this operator beyond the fp32 registered above, so there is nothing to add
// under a macro of its own.
}  // namespace mindspore::kernel
