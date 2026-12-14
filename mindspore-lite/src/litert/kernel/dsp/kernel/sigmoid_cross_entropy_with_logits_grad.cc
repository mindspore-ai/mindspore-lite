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

#include "src/litert/kernel/dsp/kernel/sigmoid_cross_entropy_with_logits_grad.h"

#include <cstdint>
#include <limits>

#include "src/common/utils.h"
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad;

namespace mindspore::kernel {
namespace {
// The device counts the elements in an int.
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
// Activation 0 is "none": the scaling multiply must not add an activation on top.
constexpr int kActivationNone = 0;

bool IsSupportedDtype(TypeId dtype) {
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
}  // namespace

SigmoidCrossEntropyWithLogitsGradDSPKernel::~SigmoidCrossEntropyWithLogitsGradDSPKernel() {
  if (allocator_ != nullptr && scratch_ != nullptr) {
    allocator_->Free(scratch_);
    scratch_ = nullptr;
  }
  scratch_bytes_ = 0;
  allocator_ = nullptr;
}

int SigmoidCrossEntropyWithLogitsGradDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad expects " << INPUT_TENSOR_SIZE_3
                  << " inputs (logits, labels, dloss), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad expects " << OUTPUT_TENSOR_SIZE_1 << " output, got "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *logits = in_tensors_[kSceglLogitsIdx];
  const lite::Tensor *labels = in_tensors_[kSceglLabelsIdx];
  const lite::Tensor *dloss = in_tensors_[kSceglDlossIdx];
  const lite::Tensor *out = out_tensors_[0];
  if (logits == nullptr || labels == nullptr || dloss == nullptr || out == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad operand is null.";
    return RET_ERROR;
  }
  const auto data_type = logits->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad unsupported dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (labels->data_type() != data_type || dloss->data_type() != data_type || out->data_type() != data_type) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad needs one width for logits, labels, dloss and output, got "
                  << static_cast<int>(data_type) << ", " << static_cast<int>(labels->data_type()) << ", "
                  << static_cast<int>(dloss->data_type()) << " and " << static_cast<int>(out->data_type()) << ".";
    return RET_ERROR;
  }
  if (logits->shape() != labels->shape() || logits->shape() != dloss->shape() || logits->shape() != out->shape()) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad operands must have the same shape.";
    return RET_ERROR;
  }
  const auto elements = logits->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad holds " << elements
                  << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsGradDSPKernel::CheckSpecs() { return CheckOperands(); }

int SigmoidCrossEntropyWithLogitsGradDSPKernel::CheckScratch(size_t bytes) {
  // A resized graph may skip Prepare, so the cached allocator is checked before it is used.
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad allocator is null.";
    return RET_ERROR;
  }
  if (scratch_ != nullptr && scratch_bytes_ >= bytes) {
    return RET_OK;
  }
  if (scratch_ != nullptr) {
    allocator_->Free(scratch_);
    scratch_ = nullptr;
    scratch_bytes_ = 0;
  }
  scratch_ = allocator_->Malloc(bytes);
  if (scratch_ == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad scratch buffer of " << bytes << " bytes was not allocated.";
    return RET_ERROR;
  }
  scratch_bytes_ = bytes;
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsGradDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *logits = in_tensors_[kSceglLogitsIdx];
  auto *labels = in_tensors_[kSceglLabelsIdx];
  auto *dloss = in_tensors_[kSceglDlossIdx];
  auto *output = out_tensors_[0];
  if (logits->data() == nullptr || labels->data() == nullptr || dloss->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad data is null.";
    return RET_ERROR;
  }
  const auto data_type = logits->data_type();
  const auto element_size = lite::DataTypeSize(data_type);
  const auto elements = logits->ElementsNum();
  // The scratch is sized in bytes, so the multiply is checked against size_t before it is used.
  if (element_size == 0 || static_cast<size_t>(elements) > std::numeric_limits<size_t>::max() / element_size) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad tensor of " << elements
                  << " elements does not fit a byte count.";
    return RET_ERROR;
  }
  const size_t bytes = static_cast<size_t>(elements) * element_size;
  if (CheckScratch(bytes) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t logits_ptr = allocator_->GetDeviceMemPtr(logits->data());
  const uint64_t labels_ptr = allocator_->GetDeviceMemPtr(labels->data());
  const uint64_t dloss_ptr = allocator_->GetDeviceMemPtr(dloss->data());
  const uint64_t output_ptr = allocator_->GetDeviceMemPtr(output->data());
  const uint64_t scratch_ptr = allocator_->GetDeviceMemPtr(scratch_);
  if (logits_ptr == 0 || labels_ptr == 0 || dloss_ptr == 0 || output_ptr == 0 || scratch_ptr == 0) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogitsGrad device memory pointer is null.";
    return RET_ERROR;
  }
  // The device kernel produces sigmoid(logits) - labels only, so the incoming gradient is folded in by a second
  // elementwise multiply instead of being read again on the host.
  int ret = sigmoid_cross_entropy_with_logits_grad_func(
    logits_ptr, labels_ptr, scratch_ptr, static_cast<int>(logits->ElementsNum()), static_cast<unsigned int>(core_mask_),
    static_cast<int>(data_type), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " gradient run failed!";
    return RET_ERROR;
  }
  auto shape = logits->shape();
  const int ndim = static_cast<int>(shape.size());
  ret = mul_func(scratch_ptr, dloss_ptr, output_ptr, shape.data(), ndim, shape.data(), ndim, shape.data(), ndim,
                 kActivationNone, static_cast<unsigned int>(core_mask_), static_cast<int>(data_type),
                 static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " scaling run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SigmoidCrossEntropyWithLogitsGrad,
           DSPKernelCreator<SigmoidCrossEntropyWithLogitsGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SigmoidCrossEntropyWithLogitsGrad,
           DSPKernelCreator<SigmoidCrossEntropyWithLogitsGradDSPKernel>)
#endif

// FT78 lists float32 only for this operator, which the unconditional registration above already covers.
}  // namespace mindspore::kernel
