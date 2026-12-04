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
#include "src/litert/kernel/dsp/kernel/lrn.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/local_response_norm_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LRN;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The channel axis is the innermost one, which is the axis the device walks a row of.
constexpr size_t kMinRank = 1;
constexpr int64_t kMaxCount = std::numeric_limits<int>::max();
// The window is counted in channels, and the power of the sum is taken with the exponent the parameter names.
constexpr int kMinDepthRadius = 0;

bool IsSupportedLRNDtype(TypeId dtype) {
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

bool IsFiniteNonNegative(float value) { return std::isfinite(value) && value >= 0.0f; }
}  // namespace

int LRNDSPKernel::Prepare() { return CheckSpecs(); }

int LRNDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "LRN kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "LRN expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "LRN expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "LRN " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedLRNDtype(data_type)) {
    MS_LOG(ERROR) << "LRN unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one width and writes the result in it.
  if (tensors[1]->data_type() != data_type) {
    MS_LOG(ERROR) << "LRN output dtype " << static_cast<int>(tensors[1]->data_type()) << " against the input dtype "
                  << static_cast<int>(data_type) << "; the result is written in the width it was read in.";
    return RET_ERROR;
  }
  // The device fills the buffer in the order of the input, so an output of another shape would be read back scrambled
  // while every element count still agreed: the shapes are compared as they stand.
  if (tensors[1]->shape() != tensors[0]->shape()) {
    MS_LOG(ERROR) << "LRN output shape differs from the input shape; normalization keeps the shape.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const LocalResponseNormParameter *>(op_parameter_);
  // The window, the scale, the exponent and the steadier are all read as they stand: a negative one is not a
  // normalization the device can carry out.
  if (param->depth_radius_ < kMinDepthRadius) {
    MS_LOG(ERROR) << "LRN depth radius is " << param->depth_radius_ << ", which counts backwards from a channel.";
    return RET_ERROR;
  }
  if (!IsFiniteNonNegative(param->alpha_) || !IsFiniteNonNegative(param->beta_) || !IsFiniteNonNegative(param->bias_)) {
    MS_LOG(ERROR) << "LRN carries alpha " << param->alpha_ << ", beta " << param->beta_ << " and bias " << param->bias_
                  << "; each has to be finite and not below zero.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LRNDSPKernel::ResolveGeometry(int *channel, int *rows) const {
  if (channel == nullptr || rows == nullptr) {
    MS_LOG(ERROR) << "LRN geometry output is null.";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (in_shape.size() < kMinRank) {
    MS_LOG(ERROR) << "LRN input has rank " << in_shape.size() << ", which has no channel axis to read.";
    return RET_ERROR;
  }
  const int64_t channels = in_shape[in_shape.size() - 1];
  if (channels <= 0) {
    MS_LOG(ERROR) << "LRN channel is " << channels << ".";
    return RET_ERROR;
  }
  const auto elements = in_tensors_[kInputIdx]->ElementsNum();
  if (elements <= 0 || elements > kMaxCount) {
    MS_LOG(ERROR) << "LRN input holds " << elements << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  if (channels > kMaxCount) {
    MS_LOG(ERROR) << "LRN input holds " << channels << " channels, past what the device counts in an int.";
    return RET_ERROR;
  }
  *channel = static_cast<int>(channels);
  *rows = static_cast<int>(elements / channels);
  return RET_OK;
}

int LRNDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int channel = 0;
  int rows = 0;
  return ResolveGeometry(&channel, &rows);
}

int LRNDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated. CheckSpecs is
  // CheckOperands plus a geometry resolution and the geometry is resolved right below, so only the operand half is
  // repeated here rather than the whole contract.
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int channel = 0;
  int rows = 0;
  if (ResolveGeometry(&channel, &rows) != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "LRN DSP allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "LRN input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "LRN device pointer for " << (input_ptr == 0 ? "input" : "output") << " is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const LocalResponseNormParameter *>(op_parameter_);
  const int ret = lrn_func(input_ptr, output_ptr, rows, channel, param->depth_radius_, param->alpha_, param->beta_,
                           param->bias_, static_cast<unsigned int>(core_mask_), static_cast<int>(input->data_type()),
                           static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "LRN run failed, ret=" << ret << ", rows=" << rows << ", channel=" << channel << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LRN, DSPKernelCreator<LRNDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LRN, DSPKernelCreator<LRNDSPKernel>)
#endif
}  // namespace mindspore::kernel
