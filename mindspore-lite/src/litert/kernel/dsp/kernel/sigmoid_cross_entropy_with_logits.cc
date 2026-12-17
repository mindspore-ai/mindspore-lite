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

#include "src/litert/kernel/dsp/kernel/sigmoid_cross_entropy_with_logits.h"

#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SigmoidCrossEntropyWithLogits;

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

int SigmoidCrossEntropyWithLogitsDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits expects " << INPUT_TENSOR_SIZE_2 << " inputs (logits, labels), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits expects " << OUTPUT_TENSOR_SIZE_1 << " output, got "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *logits = in_tensors_[kScewlLogitsIdx];
  const lite::Tensor *labels = in_tensors_[kScewlLabelsIdx];
  const lite::Tensor *out = out_tensors_[0];
  if (logits == nullptr || labels == nullptr || out == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits logits, labels or output is null.";
    return RET_ERROR;
  }
  const auto data_type = logits->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits unsupported dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (labels->data_type() != data_type || out->data_type() != data_type) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits needs one width for logits, labels and output, got "
                  << static_cast<int>(data_type) << ", " << static_cast<int>(labels->data_type()) << " and "
                  << static_cast<int>(out->data_type()) << ".";
    return RET_ERROR;
  }
  if (logits->shape() != labels->shape() || logits->shape() != out->shape()) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits logits, labels and output must have the same shape.";
    return RET_ERROR;
  }
  const auto elements = logits->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits holds " << elements
                  << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsDSPKernel::CheckSpecs() { return CheckOperands(); }

int SigmoidCrossEntropyWithLogitsDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  // A resized graph may skip Prepare, so the cached allocator is checked before it is used.
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits allocator is null.";
    return RET_ERROR;
  }
  auto *logits = in_tensors_[kScewlLogitsIdx];
  auto *labels = in_tensors_[kScewlLabelsIdx];
  auto *output = out_tensors_[0];
  if (logits->data() == nullptr || labels->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits data is null.";
    return RET_ERROR;
  }
  const uint64_t logits_ptr = allocator_->GetDeviceMemPtr(logits->data());
  const uint64_t labels_ptr = allocator_->GetDeviceMemPtr(labels->data());
  const uint64_t output_ptr = allocator_->GetDeviceMemPtr(output->data());
  if (logits_ptr == 0 || labels_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits device memory pointer is null.";
    return RET_ERROR;
  }
  const int ret = sigmoid_cross_entropy_with_logits_func(
    logits_ptr, labels_ptr, output_ptr, static_cast<int>(logits->ElementsNum()), static_cast<unsigned int>(core_mask_),
    static_cast<int>(logits->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SigmoidCrossEntropyWithLogits,
           DSPKernelCreator<SigmoidCrossEntropyWithLogitsDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SigmoidCrossEntropyWithLogits,
           DSPKernelCreator<SigmoidCrossEntropyWithLogitsDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 activations. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SigmoidCrossEntropyWithLogits,
           DSPKernelCreator<SigmoidCrossEntropyWithLogitsDSPKernel>)
#endif
}  // namespace mindspore::kernel
