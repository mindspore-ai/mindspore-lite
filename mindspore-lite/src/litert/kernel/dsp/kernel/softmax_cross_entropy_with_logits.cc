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

#include "src/litert/kernel/dsp/kernel/softmax_cross_entropy_with_logits.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#include "src/common/utils.h"
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SoftmaxCrossEntropyWithLogits;

namespace mindspore::kernel {
namespace {
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
// The device keeps a row of workspace per batch element with slack; the armc test uses eight rows worth.
constexpr size_t kScratchRows = 8;
constexpr size_t kBatchRank = 2;

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// Whether every tensor carries a shape the checks below can index; a graph still guessing hands out -1 for a
// dimension it has not worked out yet.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !HasPositiveDims(tensor->shape());
  });
  return guessing == tensors.end();
}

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

SoftmaxCrossEntropyWithLogitsDSPKernel::~SoftmaxCrossEntropyWithLogitsDSPKernel() {
  if (allocator_ != nullptr) {
    if (probs_ != nullptr) {
      allocator_->Free(probs_);
      probs_ = nullptr;
    }
    if (grads_scratch_ != nullptr) {
      allocator_->Free(grads_scratch_);
      grads_scratch_ = nullptr;
    }
    if (sum_data_ != nullptr) {
      allocator_->Free(sum_data_);
      sum_data_ = nullptr;
    }
  }
  probs_bytes_ = 0;
  grads_bytes_ = 0;
  sum_bytes_ = 0;
  allocator_ = nullptr;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::Prepare() {
  // DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
  // DSPKernel::ReSize only re-runs Prepare, so the contract is settled here once the shapes are final. An
  // unsettled graph holds nothing to settle or refuse, and is left to the next Prepare and to Run.
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return CheckSpecs();
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::CheckTensorTypes(const lite::Tensor *logits, const lite::Tensor *labels,
                                                             const lite::Tensor *loss) const {
  const auto data_type = logits->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits unsupported dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (labels->data_type() != data_type || loss->data_type() != data_type) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits needs one width for logits, labels and loss, got "
                  << static_cast<int>(data_type) << ", " << static_cast<int>(labels->data_type()) << " and "
                  << static_cast<int>(loss->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::CheckTensorShapes(const lite::Tensor *logits, const lite::Tensor *labels,
                                                              const lite::Tensor *loss) const {
  if (logits->shape() != labels->shape() || logits->shape().size() != kBatchRank) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits labels must have the shape of the logits, a batch of class "
                  << "vectors.";
    return RET_ERROR;
  }
  const auto batch = logits->shape()[0];
  if (batch <= 0 || logits->shape()[1] <= 0) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits logits hold a non-positive extent.";
    return RET_ERROR;
  }
  if (loss->ElementsNum() != static_cast<int64_t>(batch)) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits loss output holds " << loss->ElementsNum() << " values against a "
                  << "batch of " << batch << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() == OUTPUT_TENSOR_SIZE_2) {
    if (out_tensors_[1] == nullptr || out_tensors_[1]->data_type() != logits->data_type() ||
        out_tensors_[1]->shape() != logits->shape()) {
      MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits grads output must share the logits shape and dtype.";
      return RET_ERROR;
    }
  }
  if (logits->ElementsNum() > kMaxElements) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits holds " << logits->ElementsNum()
                  << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits expects " << INPUT_TENSOR_SIZE_2 << " inputs (logits, labels), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() < OUTPUT_TENSOR_SIZE_1 || out_tensors_.size() > OUTPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits expects one or two outputs (loss[, grads]), got "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *logits = in_tensors_[kSoftmaxCrossLogitsIdx];
  const lite::Tensor *labels = in_tensors_[kSoftmaxCrossLabelsIdx];
  const lite::Tensor *loss = out_tensors_[0];
  if (logits == nullptr || labels == nullptr || loss == nullptr) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits logits, labels or loss is null.";
    return RET_ERROR;
  }
  if (CheckTensorTypes(logits, labels, loss) != RET_OK) {
    return RET_ERROR;
  }
  return CheckTensorShapes(logits, labels, loss);
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::ResolveShape() {
  const auto &shape = in_tensors_[kSoftmaxCrossLogitsIdx]->shape();
  batch_size_ = shape[0];
  num_classes_ = shape[1];
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::EnsureScratch(size_t probs_bytes, size_t grads_bytes, size_t sum_bytes) {
  if (probs_ == nullptr || probs_bytes_ < probs_bytes) {
    if (probs_ != nullptr) {
      allocator_->Free(probs_);
      probs_ = nullptr;
    }
    probs_ = allocator_->Malloc(probs_bytes);
    if (probs_ == nullptr) {
      MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits probabilities buffer was not allocated.";
      return RET_ERROR;
    }
    probs_bytes_ = probs_bytes;
  }
  if (grads_bytes > 0 && (grads_scratch_ == nullptr || grads_bytes_ < grads_bytes)) {
    if (grads_scratch_ != nullptr) {
      allocator_->Free(grads_scratch_);
      grads_scratch_ = nullptr;
    }
    grads_scratch_ = allocator_->Malloc(grads_bytes);
    if (grads_scratch_ == nullptr) {
      MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits grads buffer was not allocated.";
      return RET_ERROR;
    }
    grads_bytes_ = grads_bytes;
  }
  if (sum_data_ == nullptr || sum_bytes_ < sum_bytes) {
    if (sum_data_ != nullptr) {
      allocator_->Free(sum_data_);
      sum_data_ = nullptr;
    }
    sum_data_ = allocator_->Malloc(sum_bytes);
    if (sum_data_ == nullptr) {
      MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits sum buffer was not allocated.";
      return RET_ERROR;
    }
    sum_bytes_ = sum_bytes;
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveShape();
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::CheckData() const {
  auto *logits = in_tensors_[kSoftmaxCrossLogitsIdx];
  auto *labels = in_tensors_[kSoftmaxCrossLabelsIdx];
  auto *loss = out_tensors_[0];
  if (logits->data() == nullptr || labels->data() == nullptr || loss->data() == nullptr) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits logits, labels or loss data is null.";
    return RET_ERROR;
  }
  if (out_tensors_.size() == OUTPUT_TENSOR_SIZE_2) {
    if (out_tensors_[1] == nullptr || out_tensors_[1]->data() == nullptr) {
      MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits grads data is null.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::EnsureAllocator() {
  if (allocator_ == nullptr) {
    allocator_ = dsp_runtime_->GetAllocator();
    if (allocator_ == nullptr) {
      MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits DSP allocator is null.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (EnsureAllocator() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckData() != RET_OK) {
    return RET_ERROR;
  }
  auto *logits = in_tensors_[kSoftmaxCrossLogitsIdx];
  auto *labels = in_tensors_[kSoftmaxCrossLabelsIdx];
  auto *loss = out_tensors_[0];
  const auto data_type = logits->data_type();
  const auto element_bytes = lite::DataTypeSize(data_type);
  const size_t total = static_cast<size_t>(batch_size_) * static_cast<size_t>(num_classes_);
  const size_t probs_bytes = total * element_bytes;
  const size_t sum_bytes = static_cast<size_t>(batch_size_) * kScratchRows * element_bytes;
  const bool need_grads = out_tensors_.size() == OUTPUT_TENSOR_SIZE_2;
  // The device reads a grads pointer whether or not the graph carries a grads output: without one it writes
  // nothing there, so a single element of scratch is a valid placeholder.
  const size_t grads_bytes = need_grads ? 0 : element_bytes;
  if (EnsureScratch(probs_bytes, grads_bytes, sum_bytes) != RET_OK) {
    return RET_ERROR;
  }
  std::memset(probs_, 0, probs_bytes);
  std::memset(sum_data_, 0, sum_bytes);
  lite::Tensor *grads_tensor = need_grads ? out_tensors_[1] : nullptr;
  const uint64_t logits_ptr = allocator_->GetDeviceMemPtr(logits->data());
  const uint64_t labels_ptr = allocator_->GetDeviceMemPtr(labels->data());
  const uint64_t probs_ptr = allocator_->GetDeviceMemPtr(probs_);
  const uint64_t grads_ptr = allocator_->GetDeviceMemPtr(need_grads ? grads_tensor->data() : grads_scratch_);
  const uint64_t loss_ptr = allocator_->GetDeviceMemPtr(loss->data());
  const uint64_t sum_ptr = allocator_->GetDeviceMemPtr(sum_data_);
  if (logits_ptr == 0 || labels_ptr == 0 || probs_ptr == 0 || grads_ptr == 0 || loss_ptr == 0 || sum_ptr == 0) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropyWithLogits device pointer is null.";
    return RET_ERROR;
  }
  const int ret = softmax_cross_entropy_with_logits_func(
    logits_ptr, labels_ptr, probs_ptr, grads_ptr, loss_ptr, sum_ptr, batch_size_, num_classes_, need_grads ? 1 : 0,
    static_cast<unsigned int>(core_mask_), static_cast<int>(data_type), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SoftmaxCrossEntropyWithLogits,
           DSPKernelCreator<SoftmaxCrossEntropyWithLogitsDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 logits and labels.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SoftmaxCrossEntropyWithLogits,
           DSPKernelCreator<SoftmaxCrossEntropyWithLogitsDSPKernel>)
#endif

// FT78 lists int8 as well, but its device path keeps the probabilities, grads and loss in float32 while the Lite
// output tensors carry the input width, so the int8 form is left to the CPU kernel.
}  // namespace mindspore::kernel
