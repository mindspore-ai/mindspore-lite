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

#include "src/litert/kernel/dsp/kernel/smooth_l1_loss.h"

#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/smooth_l1_loss.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SmoothL1Loss;

namespace mindspore::kernel {
namespace {
// The device counts the elements in an int.
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int SmoothL1LossDSPKernel::Prepare() { return CheckSpecs(); }

int SmoothL1LossDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SmoothL1Loss parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "SmoothL1Loss expects " << INPUT_TENSOR_SIZE_2 << " inputs (predict, target), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SmoothL1Loss expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *predict = in_tensors_[kSmoothL1PredictIdx];
  const lite::Tensor *target = in_tensors_[kSmoothL1TargetIdx];
  const lite::Tensor *out = out_tensors_[0];
  if (predict == nullptr || target == nullptr || out == nullptr) {
    MS_LOG(ERROR) << "SmoothL1Loss predict, target or output is null.";
    return RET_ERROR;
  }
  const auto data_type = predict->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SmoothL1Loss unsupported dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (target->data_type() != data_type || out->data_type() != data_type) {
    MS_LOG(ERROR) << "SmoothL1Loss needs one width for predict, target and output, got " << static_cast<int>(data_type)
                  << ", " << static_cast<int>(target->data_type()) << " and " << static_cast<int>(out->data_type())
                  << ".";
    return RET_ERROR;
  }
  if (predict->shape() != target->shape() || predict->shape() != out->shape()) {
    MS_LOG(ERROR) << "SmoothL1Loss predict, target and output must have the same shape.";
    return RET_ERROR;
  }
  const auto elements = predict->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "SmoothL1Loss holds " << elements << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  // The quadratic branch divides by beta, so a non-positive beta would turn the loss into infinities.
  const auto *param = reinterpret_cast<const SmoothL1LossParameter *>(op_parameter_);
  if (!(param->beta_ > 0.0f)) {
    MS_LOG(ERROR) << "SmoothL1Loss beta must be positive, got " << param->beta_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SmoothL1LossDSPKernel::CheckSpecs() { return CheckOperands(); }

int SmoothL1LossDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *predict = in_tensors_[kSmoothL1PredictIdx];
  auto *target = in_tensors_[kSmoothL1TargetIdx];
  auto *output = out_tensors_[0];
  if (predict->data() == nullptr || target->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SmoothL1Loss data is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SmoothL1Loss DSP allocator is null.";
    return RET_ERROR;
  }
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  const uint64_t predict_ptr = allocator->GetDeviceMemPtr(predict->data());
  const uint64_t target_ptr = allocator->GetDeviceMemPtr(target->data());
  if (out_ptr == 0 || predict_ptr == 0 || target_ptr == 0) {
    MS_LOG(ERROR) << "SmoothL1Loss device memory pointer is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SmoothL1LossParameter *>(op_parameter_);
  const int ret = smooth_l1_loss_func(out_ptr, predict_ptr, target_ptr, static_cast<int>(predict->ElementsNum()),
                                      param->beta_, static_cast<unsigned int>(core_mask_),
                                      static_cast<int>(predict->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SmoothL1Loss, DSPKernelCreator<SmoothL1LossDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SmoothL1Loss, DSPKernelCreator<SmoothL1LossDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SmoothL1Loss, DSPKernelCreator<SmoothL1LossDSPKernel>)
#endif
}  // namespace mindspore::kernel
