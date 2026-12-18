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

#include "src/litert/kernel/dsp/kernel/split_with_overlap.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SplitWithOverlap;

namespace mindspore::kernel {

constexpr int kMinNumSplit = 2;
constexpr int kMaxShapeSize = 8;

static bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16 || dtype == kNumberTypeComplex64) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}

int SplitWithOverlapDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "split_with_overlap expects one input.";
    return RET_ERROR;
  }
  if (out_tensors_.size() < static_cast<size_t>(kMinNumSplit)) {
    MS_LOG(ERROR) << "split_with_overlap expects at least two outputs.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "split_with_overlap param is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[0];
  if (input == nullptr) {
    MS_LOG(ERROR) << "split_with_overlap input tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type())) {
    MS_LOG(ERROR) << "split_with_overlap unsupported dtype.";
    return RET_ERROR;
  }
  if (param_->num_split_ < kMinNumSplit || param_->num_split_ > SPLIT_MAX_SLICE_NUM ||
      static_cast<size_t>(param_->num_split_) != out_tensors_.size()) {
    MS_LOG(ERROR) << "split_with_overlap num_split/output size invalid.";
    return RET_ERROR;
  }
  const auto &shape = input->shape();
  if (shape.empty() || param_->split_dim_ < 0 || param_->split_dim_ >= static_cast<int>(shape.size())) {
    MS_LOG(ERROR) << "split_with_overlap split_dim invalid.";
    return RET_ERROR;
  }
  for (const auto *output : out_tensors_) {
    if (output == nullptr || output->data_type() != input->data_type()) {
      MS_LOG(ERROR) << "split_with_overlap output dtype mismatch or null.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SplitWithOverlapDSPKernel::CheckRunPreconditions() {
  if (param_ == nullptr || in_tensors_.empty() || in_tensors_[0] == nullptr) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel param/input invalid.";
    return RET_ERROR;
  }
  const auto &shape = in_tensors_[0]->shape();
  if (shape.empty() || shape.size() > kMaxShapeSize || param_->split_dim_ < 0 ||
      param_->split_dim_ >= static_cast<int>(shape.size())) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel invalid shape or split_dim.";
    return RET_ERROR;
  }
  if (param_->num_split_ < kMinNumSplit || param_->num_split_ > SPLIT_MAX_SLICE_NUM ||
      out_tensors_.size() != static_cast<size_t>(param_->num_split_)) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel output size != num_split.";
    return RET_ERROR;
  }
  for (const auto *output : out_tensors_) {
    if (output == nullptr || output->data() == nullptr) {
      MS_LOG(ERROR) << "SplitWithOverlapDSPKernel output tensor/data is null.";
      return RET_ERROR;
    }
    if (output->shape().size() != shape.size()) {
      MS_LOG(ERROR) << "SplitWithOverlapDSPKernel output rank mismatch.";
      return RET_ERROR;
    }
  }
  for (int i = 0; i < param_->num_split_; ++i) {
    if (param_->ratio_[i] < 0 || param_->extend_top_[i] < 0 || param_->extend_bottom_[i] < 0) {
      MS_LOG(ERROR) << "SplitWithOverlapDSPKernel ratio/extend values must be non-negative.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SplitWithOverlapDSPKernel::CalculateIndices(const std::vector<int> &shape, std::vector<int> *start,
                                                std::vector<int> *end) {
  int64_t total_blocks = 0;
  for (int i = 0; i < param_->num_split_; ++i) {
    total_blocks += param_->ratio_[i];
  }
  if (total_blocks <= 0 || total_blocks > INT32_MAX) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel total ratio is not positive.";
    return RET_ERROR;
  }
  const int split_dim_size = shape[param_->split_dim_];
  std::vector<int> borders;
  borders.emplace_back(0);
  int64_t visited = 0;
  for (int i = 0; i < param_->num_split_ - 1; ++i) {
    visited += param_->ratio_[i];
    if (split_dim_size < 0 || visited > INT32_MAX || param_->ratio_[i] < 0) {
      return RET_ERROR;
    }
    const int64_t product = static_cast<int64_t>(split_dim_size) * visited;
    borders.push_back(static_cast<int>((product + total_blocks - 1) / total_blocks));
  }
  borders.emplace_back(split_dim_size);
  for (int i = 0; i < param_->num_split_; ++i) {
    const int64_t start_idx = static_cast<int64_t>(borders[i]) - param_->extend_top_[i];
    const int64_t end_idx = static_cast<int64_t>(borders[i + 1]) + param_->extend_bottom_[i];
    if (start_idx < 0 || end_idx > split_dim_size || end_idx <= start_idx) {
      return RET_ERROR;
    }
    start->push_back(static_cast<int>(start_idx));
    end->push_back(static_cast<int>(end_idx));
  }
  return RET_OK;
}

int SplitWithOverlapDSPKernel::Prepare() { return RET_OK; }

int SplitWithOverlapDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[0];
  const auto &shape = input->shape();
  std::vector<int> start_indices;
  std::vector<int> end_indices;
  if (CalculateIndices(shape, &start_indices, &end_indices) != RET_OK) {
    return RET_ERROR;
  }
  for (int i = 0; i < param_->num_split_; ++i) {
    std::vector<int> expected(shape.begin(), shape.end());
    expected[param_->split_dim_] = end_indices[i] - start_indices[i];
    if (out_tensors_[i]->shape() != expected) {
      MS_LOG(ERROR) << "SplitWithOverlapDSPKernel output shape mismatch.";
      return RET_ERROR;
    }
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr || input->data() == nullptr) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel allocator/input invalid.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  std::vector<uint64_t> outputs(param_->num_split_);
  for (int i = 0; i < param_->num_split_; ++i) {
    outputs[i] = allocator->GetDeviceMemPtr(out_tensors_[i]->data());
  }
  if (in_ptr == 0) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel input device ptr is null.";
    return RET_ERROR;
  }
  if (std::any_of(outputs.begin(), outputs.end(), [](uint64_t p) { return p == 0; })) {
    MS_LOG(ERROR) << "SplitWithOverlapDSPKernel output device ptr is null.";
    return RET_ERROR;
  }

  std::vector<int> input_shape(shape.begin(), shape.end());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = split_with_overlap_func(in_ptr, outputs.data(), param_->num_split_, param_->split_dim_, input_shape.data(),
                                    static_cast<int>(input_shape.size()), start_indices.data(), end_indices.data(),
                                    core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 and complex64.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and complex128. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SplitWithOverlap, DSPKernelCreator<SplitWithOverlapDSPKernel>)
#endif
}  // namespace mindspore::kernel
