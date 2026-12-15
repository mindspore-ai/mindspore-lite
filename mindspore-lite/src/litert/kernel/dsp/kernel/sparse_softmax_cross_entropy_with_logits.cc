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

#include "src/litert/kernel/dsp/kernel/sparse_softmax_cross_entropy_with_logits.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#include "src/common/utils.h"
#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/softmax_crossentropy_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits;

namespace mindspore::kernel {
namespace {
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
// The device keeps a row of workspace per batch element with slack; the armc test uses eight rows worth.
constexpr size_t kScratchRows = 8;
constexpr size_t kBatchRank = 2;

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

SparseSoftmaxCrossEntropyWithLogitsDSPKernel::~SparseSoftmaxCrossEntropyWithLogitsDSPKernel() {
  if (allocator_ != nullptr) {
    if (probs_ != nullptr) {
      allocator_->Free(probs_);
      probs_ = nullptr;
    }
    if (sum_data_ != nullptr) {
      allocator_->Free(sum_data_);
      sum_data_ = nullptr;
    }
    if (partial_losses_ != nullptr) {
      allocator_->Free(partial_losses_);
      partial_losses_ = nullptr;
    }
  }
  probs_bytes_ = 0;
  sum_bytes_ = 0;
  partial_bytes_ = 0;
  allocator_ = nullptr;
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return CheckSpecs();
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits expects " << INPUT_TENSOR_SIZE_2
                  << " inputs (logits, labels), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits expects " << OUTPUT_TENSOR_SIZE_1 << " output, got "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *logits = in_tensors_[kSparseSoftmaxLogitsIdx];
  const lite::Tensor *labels = in_tensors_[kSparseSoftmaxLabelsIdx];
  const lite::Tensor *output = out_tensors_[0];
  if (logits == nullptr || labels == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits logits, labels or output is null.";
    return RET_ERROR;
  }
  const auto data_type = logits->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits unsupported logits dtype " << static_cast<int>(data_type)
                  << ".";
    return RET_ERROR;
  }
  if (labels->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits labels must be int32, got "
                  << static_cast<int>(labels->data_type()) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != data_type) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits output dtype " << static_cast<int>(output->data_type())
                  << " against the logits dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (logits->shape().size() != kBatchRank) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits logits have rank " << logits->shape().size()
                  << "; the device reads a batch of class vectors.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SoftmaxCrossEntropyParameter *>(op_parameter_);
  const auto batch = logits->shape()[0];
  const auto classes = logits->shape()[1];
  if (batch <= 0 || classes <= 0) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits logits hold a non-positive extent.";
    return RET_ERROR;
  }
  if (labels->ElementsNum() != static_cast<int64_t>(batch)) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits labels hold " << labels->ElementsNum()
                  << " values against a batch of " << batch << ".";
    return RET_ERROR;
  }
  if (param->is_grad_) {
    if (output->shape() != logits->shape()) {
      MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits grads output must have the shape of the logits.";
      return RET_ERROR;
    }
  } else if (output->ElementsNum() != 1) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits loss output holds " << output->ElementsNum()
                  << " values; the mean loss is one value.";
    return RET_ERROR;
  }
  if (logits->ElementsNum() > kMaxElements) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits holds " << logits->ElementsNum()
                  << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::ResolveShape() {
  const auto &shape = in_tensors_[kSparseSoftmaxLogitsIdx]->shape();
  batch_size_ = shape[0];
  num_classes_ = shape[1];
  return RET_OK;
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::ValidateLabels() const {
  // The device reads a label per row: it has to name a class of its row.
  const auto *labels = reinterpret_cast<const int32_t *>(in_tensors_[kSparseSoftmaxLabelsIdx]->data());
  if (labels == nullptr) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits labels data is null.";
    return RET_ERROR;
  }
  const auto *labels_end = labels + batch_size_;
  const auto *invalid_label =
    std::find_if(labels, labels_end, [this](int32_t label) { return label < 0 || label >= num_classes_; });
  if (invalid_label != labels_end) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits label " << *invalid_label << " of row "
                  << invalid_label - labels << " is outside " << num_classes_ << " classes.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::EnsureScratch(size_t probs_bytes, size_t sum_bytes,
                                                                size_t partial_bytes) {
  if (probs_ == nullptr || probs_bytes_ < probs_bytes) {
    if (probs_ != nullptr) {
      allocator_->Free(probs_);
      probs_ = nullptr;
    }
    probs_ = allocator_->Malloc(probs_bytes);
    if (probs_ == nullptr) {
      MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits probabilities buffer was not allocated.";
      return RET_ERROR;
    }
    probs_bytes_ = probs_bytes;
  }
  if (sum_data_ == nullptr || sum_bytes_ < sum_bytes) {
    if (sum_data_ != nullptr) {
      allocator_->Free(sum_data_);
      sum_data_ = nullptr;
    }
    sum_data_ = allocator_->Malloc(sum_bytes);
    if (sum_data_ == nullptr) {
      MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits sum buffer was not allocated.";
      return RET_ERROR;
    }
    sum_bytes_ = sum_bytes;
  }
  if (partial_losses_ == nullptr || partial_bytes_ < partial_bytes) {
    if (partial_losses_ != nullptr) {
      allocator_->Free(partial_losses_);
      partial_losses_ = nullptr;
    }
    partial_losses_ = allocator_->Malloc(partial_bytes);
    if (partial_losses_ == nullptr) {
      MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits partial loss buffer was not allocated.";
      return RET_ERROR;
    }
    partial_bytes_ = partial_bytes;
  }
  return RET_OK;
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveShape();
}

int SparseSoftmaxCrossEntropyWithLogitsDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  // A resized graph may skip Prepare, so the allocator is taken again here rather than trusted from it.
  if (allocator_ == nullptr) {
    allocator_ = dsp_runtime_->GetAllocator();
    if (allocator_ == nullptr) {
      MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits DSP allocator is null.";
      return RET_ERROR;
    }
  }
  auto *logits = in_tensors_[kSparseSoftmaxLogitsIdx];
  auto *labels = in_tensors_[kSparseSoftmaxLabelsIdx];
  auto *output = out_tensors_[0];
  if (logits->data() == nullptr || labels->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits data is null.";
    return RET_ERROR;
  }
  // The label values are read here rather than at creation: a label operand may only be filled at run time.
  if (ValidateLabels() != RET_OK) {
    return RET_ERROR;
  }
  const auto data_type = logits->data_type();
  const auto element_bytes = lite::DataTypeSize(data_type);
  const size_t total = static_cast<size_t>(batch_size_) * static_cast<size_t>(num_classes_);
  const size_t probs_bytes = total * element_bytes;
  // The device keeps a row of workspace per batch element with slack, and never less than a row per class.
  const size_t row_span = std::max(static_cast<size_t>(num_classes_), kScratchRows);
  const size_t sum_bytes = static_cast<size_t>(batch_size_) * row_span * element_bytes;
  const size_t partial_bytes = static_cast<size_t>(batch_size_) * row_span * sizeof(float);
  if (EnsureScratch(probs_bytes, sum_bytes, partial_bytes) != RET_OK) {
    return RET_ERROR;
  }
  std::memset(probs_, 0, probs_bytes);
  std::memset(sum_data_, 0, sum_bytes);
  std::memset(partial_losses_, 0, partial_bytes);
  const uint64_t logits_ptr = allocator_->GetDeviceMemPtr(logits->data());
  const uint64_t labels_ptr = allocator_->GetDeviceMemPtr(labels->data());
  const uint64_t probs_ptr = allocator_->GetDeviceMemPtr(probs_);
  const uint64_t output_ptr = allocator_->GetDeviceMemPtr(output->data());
  const uint64_t sum_ptr = allocator_->GetDeviceMemPtr(sum_data_);
  const uint64_t partial_ptr = allocator_->GetDeviceMemPtr(partial_losses_);
  if (logits_ptr == 0 || labels_ptr == 0 || probs_ptr == 0 || output_ptr == 0 || sum_ptr == 0 || partial_ptr == 0) {
    MS_LOG(ERROR) << "SparseSoftmaxCrossEntropyWithLogits device pointer is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SoftmaxCrossEntropyParameter *>(op_parameter_);
  const int is_grad = param->is_grad_ ? 1 : 0;
  const int ret = sparse_softmax_cross_entropy_with_logits_func(
    logits_ptr, labels_ptr, probs_ptr, output_ptr, sum_ptr, partial_ptr, batch_size_, num_classes_, is_grad,
    static_cast<unsigned int>(core_mask_), static_cast<int>(data_type), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SparseSoftmaxCrossEntropyWithLogits,
           DSPKernelCreator<SparseSoftmaxCrossEntropyWithLogitsDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 logits.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SparseSoftmaxCrossEntropyWithLogits,
           DSPKernelCreator<SparseSoftmaxCrossEntropyWithLogitsDSPKernel>)
#endif

// FT78 lists float32 only for this operator, covered by the unconditional registration above.
}  // namespace mindspore::kernel
