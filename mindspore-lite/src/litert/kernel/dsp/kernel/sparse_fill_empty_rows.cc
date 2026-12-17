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

#include "src/litert/kernel/dsp/kernel/sparse_fill_empty_rows.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SparseFillEmptyRows;

namespace mindspore::kernel {

namespace {
constexpr size_t kIndicesIdx = 0;
constexpr size_t kValuesIdx = 1;
constexpr size_t kDenseShapeIdx = 2;
constexpr size_t kDefaultValueIdx = 3;
constexpr size_t kYIndicesIdx = 0;
constexpr size_t kYValuesIdx = 1;
constexpr size_t kEmptyRowIndicatorIdx = 2;
constexpr size_t kReverseIndexMapIdx = 3;
constexpr size_t kIndicesRank = 2;
// Each dense row contributes at least one output element (its own values, or a fill).
constexpr int32_t kMinElementsPerRow = 1;
}  // namespace

SparseFillEmptyRowsDSPKernel::~SparseFillEmptyRowsDSPKernel() {
  if (allocator_ != nullptr) {
    if (scratch_buffer_ != nullptr) {
      allocator_->Free(scratch_buffer_);
      scratch_buffer_ = nullptr;
    }
    if (filled_count_buffer_ != nullptr) {
      allocator_->Free(filled_count_buffer_);
      filled_count_buffer_ = nullptr;
    }
  }
  allocator_ = nullptr;
}

int SparseFillEmptyRowsDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_4) {
    MS_LOG(ERROR) << "SparseFillEmptyRows unexpected input size: " << in_tensors_.size();
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_3 && out_tensors_.size() != OUTPUT_TENSOR_SIZE_4) {
    MS_LOG(ERROR) << "SparseFillEmptyRows unexpected output size: " << out_tensors_.size();
    return RET_ERROR;
  }
  auto *indices = in_tensors_[kIndicesIdx];
  auto *dense_shape = in_tensors_[kDenseShapeIdx];
  if (indices->shape().size() != kIndicesRank) {
    MS_LOG(ERROR) << "SparseFillEmptyRows indices must be rank 2, got " << indices->shape().size();
    return RET_ERROR;
  }
  if (indices->data_type() != kNumberTypeInt32 || dense_shape->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "SparseFillEmptyRows expects int32 indices/dense_shape.";
    return RET_ERROR;
  }
  if (indices->shape()[1] < 1) {
    MS_LOG(ERROR) << "SparseFillEmptyRows indices inner dim must be >= 1, got " << indices->shape()[1];
    return RET_ERROR;
  }
  const auto value_type = in_tensors_[kValuesIdx]->data_type();
  if (in_tensors_[kDefaultValueIdx]->data_type() != value_type ||
      out_tensors_[kYValuesIdx]->data_type() != value_type) {
    MS_LOG(ERROR) << "SparseFillEmptyRows values/default_value/y_values dtype mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::Prepare() {
  // Output shapes carry -1 at creation, so DSPKernelCreator skips the create-time
  // CheckSpecs(); re-validate here (same as log_grad/lrn/etc.) and also guard InferShape.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "SparseFillEmptyRows allocator is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::InferShape() {
  // This op's infer always returns INVALID, so derive the output shapes here. This keeps
  // DSPKernel::ReSize working (its InferShape() must succeed before Prepare() is called).
  // ReSize() runs InferShape() before Prepare(), and the creator skipped CheckSpecs (all -1
  // outputs), so validate counts/dtypes here to avoid OOB on out_tensors_[kEmptyRowIndicatorIdx].
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (ComputeLayout() != RET_OK) {
    return RET_ERROR;
  }

  out_tensors_[kYIndicesIdx]->set_shape({static_cast<int>(out_elems_), static_cast<int>(rank_)});
  out_tensors_[kYValuesIdx]->set_shape({static_cast<int>(out_elems_)});
  out_tensors_[kEmptyRowIndicatorIdx]->set_shape({static_cast<int>(dense_rows_)});
  if (out_tensors_.size() == OUTPUT_TENSOR_SIZE_4) {
    out_tensors_[kReverseIndexMapIdx]->set_shape({static_cast<int>(n_)});
  }
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::ComputeLayout() {
  // Pure computation of rows_prefix_ / out_elems_ from the current inputs; does not
  // touch tensor shapes so it is safe to call from both InferShape() and Run().
  auto *indices = in_tensors_[kIndicesIdx];
  auto *dense_shape = in_tensors_[kDenseShapeIdx];
  if (indices->data() == nullptr || dense_shape->data() == nullptr) {
    MS_LOG(ERROR) << "SparseFillEmptyRows input data is null at layout.";
    return RET_ERROR;
  }
  if (indices->shape().size() != kIndicesRank) {
    MS_LOG(ERROR) << "SparseFillEmptyRows indices must be rank 2, got " << indices->shape().size();
    return RET_ERROR;
  }
  if (dense_shape->ElementsNum() < 1) {
    MS_LOG(ERROR) << "SparseFillEmptyRows dense_shape must have at least 1 element.";
    return RET_ERROR;
  }
  dense_rows_ = reinterpret_cast<const int32_t *>(dense_shape->data())[0];
  if (dense_rows_ < 0) {
    MS_LOG(ERROR) << "SparseFillEmptyRows dense_rows must be non-negative, got " << dense_rows_;
    return RET_ERROR;
  }
  // dense_shape is external data; bound dense_rows_ so the host per_row/rows_prefix_ vectors
  // and the device scratch/filled_count buffers cannot request an unbounded allocation
  // (which under -fno-exceptions aborts on bad_alloc instead of returning an error).
  const uint64_t max_rows = dsp_runtime_->GetMaxAllocSize() / sizeof(int32_t);
  if (static_cast<uint64_t>(dense_rows_) > max_rows) {
    MS_LOG(ERROR) << "SparseFillEmptyRows dense_rows " << dense_rows_ << " exceeds limit " << max_rows;
    return RET_ERROR;
  }
  n_ = indices->shape()[0];
  rank_ = indices->shape()[1];
  if (n_ < 0 || rank_ < 1) {
    MS_LOG(ERROR) << "SparseFillEmptyRows invalid indices shape [" << n_ << ", " << rank_ << "]";
    return RET_ERROR;
  }

  // Mirror the CPU kernel: each row contributes max(count, 1) elements, so the total is
  // the running (prefix) sum of per-row counts with a floor of one per row.
  const auto *indices_data = reinterpret_cast<const int32_t *>(indices->data());
  std::vector<int32_t> per_row(static_cast<size_t>(dense_rows_), 0);
  for (int64_t i = 0; i < n_; ++i) {
    const int32_t row = indices_data[i * rank_];
    if (row < 0 || row >= dense_rows_) {
      MS_LOG(ERROR) << "SparseFillEmptyRows row index " << row << " out of range [0, " << dense_rows_ << ").";
      return RET_ERROR;
    }
    ++per_row[row];
  }
  rows_prefix_.assign(static_cast<size_t>(dense_rows_), 0);
  for (int64_t row = 0; row < dense_rows_; ++row) {
    int32_t acc = std::max(per_row[row], kMinElementsPerRow);
    if (row > 0) {
      acc += rows_prefix_[row - 1];
    }
    rows_prefix_[row] = acc;
  }
  out_elems_ = dense_rows_ > 0 ? rows_prefix_[dense_rows_ - 1] : 0;
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::BuildRowLayout() {
  // rows_prefix_ was computed by InferShape(); materialize the scratch/filled_count
  // device buffers the SDK expects.
  if (static_cast<int64_t>(rows_prefix_.size()) != dense_rows_) {
    MS_LOG(ERROR) << "SparseFillEmptyRows row layout not ready, call InferShape first.";
    return RET_ERROR;
  }
  if (dense_rows_ == 0) {
    return RET_OK;
  }
  if (scratch_buffer_ == nullptr || filled_count_buffer_ == nullptr || scratch_rows_ != dense_rows_) {
    // Free each buffer independently: Free(nullptr) is a safe no-op, and a partial
    // allocation failure (one nullptr, one valid) must not leak the still-valid buffer.
    allocator_->Free(scratch_buffer_);
    allocator_->Free(filled_count_buffer_);
    scratch_buffer_ = nullptr;
    filled_count_buffer_ = nullptr;
    scratch_buffer_ = allocator_->Malloc(static_cast<size_t>(dense_rows_) * sizeof(int32_t));
    filled_count_buffer_ = allocator_->Malloc(static_cast<size_t>(dense_rows_) * sizeof(int32_t));
    if (scratch_buffer_ == nullptr || filled_count_buffer_ == nullptr) {
      MS_LOG(ERROR) << "SparseFillEmptyRows malloc scratch/filled_count failed.";
      return RET_ERROR;
    }
    scratch_rows_ = dense_rows_;
  }
  // Refresh every call: rows_prefix_ may change across frames even when the buffer is reused.
  std::copy(rows_prefix_.begin(), rows_prefix_.end(), reinterpret_cast<int32_t *>(scratch_buffer_));
  std::fill_n(reinterpret_cast<int32_t *>(filled_count_buffer_), dense_rows_, 0);
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::FillEmptyRowIndicator() {
  // With no rows the empty_row_indicator tensor is zero-length and MutableData() may
  // legitimately return nullptr, so return before that lookup for the legal empty input.
  if (dense_rows_ == 0) {
    return RET_OK;
  }
  // empty_row_indicator is kNumberTypeBool (1 byte per element).
  auto *indicator = reinterpret_cast<uint8_t *>(out_tensors_[kEmptyRowIndicatorIdx]->MutableData());
  if (indicator == nullptr) {
    MS_LOG(ERROR) << "SparseFillEmptyRows empty_row_indicator data is null.";
    return RET_ERROR;
  }
  // A row is "empty" when no input element falls into it.
  const auto *indices_data = reinterpret_cast<const int32_t *>(in_tensors_[kIndicesIdx]->data());
  std::vector<uint8_t> has_value(static_cast<size_t>(dense_rows_), 0);
  for (int64_t i = 0; i < n_; ++i) {
    has_value[static_cast<size_t>(indices_data[i * rank_])] = 1;
  }
  for (int64_t row = 0; row < dense_rows_; ++row) {
    indicator[row] = has_value[row] == 0 ? 1 : 0;
  }
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::ResolveDevicePtrs(DevicePtrs *ptrs) {
  uint64_t reverse_dev = 0;
  ptrs->indices = allocator_->GetDeviceMemPtr(in_tensors_[kIndicesIdx]->data());
  ptrs->values = allocator_->GetDeviceMemPtr(in_tensors_[kValuesIdx]->data());
  ptrs->y_indices = allocator_->GetDeviceMemPtr(out_tensors_[kYIndicesIdx]->data());
  ptrs->y_values = allocator_->GetDeviceMemPtr(out_tensors_[kYValuesIdx]->data());
  ptrs->default_value = allocator_->GetDeviceMemPtr(in_tensors_[kDefaultValueIdx]->data());
  ptrs->scratch = allocator_->GetDeviceMemPtr(scratch_buffer_);
  ptrs->filled_count = allocator_->GetDeviceMemPtr(filled_count_buffer_);
  if (out_tensors_.size() == OUTPUT_TENSOR_SIZE_4) {
    reverse_dev = allocator_->GetDeviceMemPtr(out_tensors_[kReverseIndexMapIdx]->data());
  }
  // A zero reverse map means the op omits that output; the SDK leaves it untouched.
  ptrs->reverse_map = reverse_dev;
  if (ptrs->indices == 0 || ptrs->values == 0 || ptrs->y_indices == 0 || ptrs->y_values == 0 ||
      ptrs->default_value == 0 || ptrs->scratch == 0 || ptrs->filled_count == 0) {
    MS_LOG(ERROR) << "SparseFillEmptyRows device ptr is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::CheckOutputShapes() {
  const auto &y_indices_shape = out_tensors_[kYIndicesIdx]->shape();
  const auto &y_values_shape = out_tensors_[kYValuesIdx]->shape();
  const auto &empty_shape = out_tensors_[kEmptyRowIndicatorIdx]->shape();
  if (y_indices_shape.size() != kIndicesRank || y_indices_shape[0] != out_elems_ || y_indices_shape[1] != rank_ ||
      y_values_shape.size() != 1 || y_values_shape[0] != out_elems_ || empty_shape.size() != 1 ||
      empty_shape[0] != dense_rows_) {
    MS_LOG(ERROR) << "SparseFillEmptyRows output shapes do not match recomputed layout, needs ReSize.";
    return RET_ERROR;
  }
  if (out_tensors_.size() == OUTPUT_TENSOR_SIZE_4) {
    const auto &rev_shape = out_tensors_[kReverseIndexMapIdx]->shape();
    if (rev_shape.size() != 1 || rev_shape[0] != n_) {
      MS_LOG(ERROR) << "SparseFillEmptyRows reverse_index_map shape mismatch, needs ReSize.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SparseFillEmptyRowsDSPKernel::Run() {
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "SparseFillEmptyRows allocator is null.";
    return RET_ERROR;
  }
  // Recompute the row layout every call: multi-frame inputs may change indices. The
  // output tensors were shaped in ReSize/InferShape; reject if they no longer match.
  if (ComputeLayout() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckOutputShapes() != RET_OK) {
    return RET_ERROR;
  }
  if (BuildRowLayout() != RET_OK) {
    return RET_ERROR;
  }
  if (FillEmptyRowIndicator() != RET_OK) {
    return RET_ERROR;
  }
  if (out_elems_ == 0) {
    return RET_OK;
  }

  DevicePtrs ptrs;
  if (ResolveDevicePtrs(&ptrs) != RET_OK) {
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(out_tensors_[kYValuesIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = sparse_fill_empty_rows_func(ptrs.indices, ptrs.values, ptrs.y_indices, ptrs.y_values, ptrs.reverse_map,
                                        static_cast<uint64_t>(n_), static_cast<uint64_t>(rank_),
                                        static_cast<uint64_t>(dense_rows_), ptrs.default_value, ptrs.scratch,
                                        ptrs.filled_count, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SparseFillEmptyRows, DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SparseFillEmptyRows, DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SparseFillEmptyRows, DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SparseFillEmptyRows,
           DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SparseFillEmptyRows, DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SparseFillEmptyRows, DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SparseFillEmptyRows, DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SparseFillEmptyRows,
           DSPKernelCreator<SparseFillEmptyRowsDSPKernel>)
#endif
}  // namespace mindspore::kernel
