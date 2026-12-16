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

#include "src/litert/kernel/dsp/kernel/split.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/split_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Split;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kSplitSizesIdx = 1;
constexpr size_t kMinInputCount = 1;
constexpr size_t kMaxInputCount = 2;
constexpr size_t kMinOutputCount = 1;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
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
}  // namespace

int SplitDSPKernel::Prepare() {
  // DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
  // DSPKernel::ReSize only re-runs Prepare, so the contract is settled here once the shapes are final. An
  // unsettled graph holds nothing to settle or refuse, and is left to the next Prepare and to Run.
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int SplitDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Split kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < kMinInputCount || in_tensors_.size() > kMaxInputCount) {
    MS_LOG(ERROR) << "Split expects " << kMinInputCount << " or " << kMaxInputCount
                  << " inputs (input[, split sizes]), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() < kMinOutputCount) {
    MS_LOG(ERROR) << "Split expects at least " << kMinOutputCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SplitParameter *>(op_parameter_);
  if (param->num_split_ <= 0 || static_cast<size_t>(param->num_split_) != out_tensors_.size()) {
    MS_LOG(ERROR) << "Split divides into " << param->num_split_ << " outputs while the graph carries "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  if (input == nullptr) {
    MS_LOG(ERROR) << "Split input is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "Split unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < out_tensors_.size(); ++i) {
    const auto *output = out_tensors_[i];
    if (output == nullptr) {
      MS_LOG(ERROR) << "Split output " << i << " is null.";
      return RET_ERROR;
    }
    if (output->data_type() != data_type) {
      MS_LOG(ERROR) << "Split output " << i << " dtype " << static_cast<int>(output->data_type())
                    << " against the input dtype " << static_cast<int>(data_type) << ".";
      return RET_ERROR;
    }
  }
  if (in_tensors_.size() == kMaxInputCount) {
    const auto *sizes = in_tensors_[kSplitSizesIdx];
    if (sizes == nullptr) {
      MS_LOG(ERROR) << "Split sizes operand is null.";
      return RET_ERROR;
    }
    if (sizes->data_type() != kNumberTypeInt32) {
      MS_LOG(ERROR) << "Split sizes operand dtype " << static_cast<int>(sizes->data_type()) << " is not int32.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SplitDSPKernel::ResolveGeometry() {
  const auto *input = in_tensors_[kInputIdx];
  const auto &shape = input->shape();
  if (shape.empty()) {
    MS_LOG(ERROR) << "Split input has no rank.";
    return RET_ERROR;
  }
  const auto invalid_dim = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  if (invalid_dim != shape.end()) {
    MS_LOG(ERROR) << "Split input holds a non-positive extent " << *invalid_dim << ".";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SplitParameter *>(op_parameter_);
  const int rank = static_cast<int>(shape.size());
  int axis = param->split_dim_;
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    MS_LOG(ERROR) << "Split axis " << param->split_dim_ << " is outside the input rank " << rank << ".";
    return RET_ERROR;
  }
  const int axis_extent = shape[static_cast<size_t>(axis)];
  if (static_cast<int>(out_tensors_.size()) > axis_extent) {
    MS_LOG(ERROR) << "Split has " << out_tensors_.size() << " outputs for an axis of extent " << axis_extent << ".";
    return RET_ERROR;
  }
  split_sizes_.clear();
  split_sizes_.reserve(out_tensors_.size());
  int64_t total = 0;
  for (size_t i = 0; i < out_tensors_.size(); ++i) {
    const auto &out_shape = out_tensors_[i]->shape();
    if (out_shape.size() != shape.size()) {
      MS_LOG(ERROR) << "Split output " << i << " has rank " << out_shape.size() << " against an input rank of " << rank
                    << ".";
      return RET_ERROR;
    }
    for (size_t dim = 0; dim < shape.size(); ++dim) {
      if (static_cast<int>(dim) == axis) {
        continue;
      }
      if (out_shape[dim] != shape[dim]) {
        MS_LOG(ERROR) << "Split output " << i << " dimension " << dim << " is " << out_shape[dim]
                      << " against the input " << shape[dim] << ".";
        return RET_ERROR;
      }
    }
    const int size = out_shape[static_cast<size_t>(axis)];
    if (size <= 0) {
      MS_LOG(ERROR) << "Split output " << i << " has a non-positive slice extent " << size << ".";
      return RET_ERROR;
    }
    total += size;
    split_sizes_.push_back(static_cast<int32_t>(size));
    const auto elements = out_tensors_[i]->ElementsNum();
    if (elements <= 0 || elements > kMaxElements) {
      MS_LOG(ERROR) << "Split output " << i << " holds " << elements << " elements, which the device counts in an int.";
      return RET_ERROR;
    }
  }
  if (total != axis_extent) {
    MS_LOG(ERROR) << "Split slices hold " << total << " values along axis " << axis << " against an input extent of "
                  << axis_extent << ".";
    return RET_ERROR;
  }
  const auto elements = input->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "Split input holds " << elements << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  input_shape_.assign(shape.begin(), shape.end());
  axis_ = axis;
  return RET_OK;
}

int SplitDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveGeometry();
}

int SplitDSPKernel::Run() {
  // Checked again: a graph whose output shape was unknown at creation never reached CheckSpecs, and a resized
  // graph may skip Prepare.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Split DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  if (input->data() == nullptr) {
    MS_LOG(ERROR) << "Split input data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  if (input_ptr == 0) {
    MS_LOG(ERROR) << "Split input device ptr is null.";
    return RET_ERROR;
  }
  std::vector<uint64_t> output_ptrs(out_tensors_.size());
  for (size_t i = 0; i < out_tensors_.size(); ++i) {
    const auto *output = out_tensors_[i];
    if (output->data() == nullptr) {
      MS_LOG(ERROR) << "Split output " << i << " data is null.";
      return RET_ERROR;
    }
    output_ptrs[i] = allocator->GetDeviceMemPtr(output->data());
    if (output_ptrs[i] == 0) {
      MS_LOG(ERROR) << "Split output " << i << " device ptr is null.";
      return RET_ERROR;
    }
  }
  const int dtype = static_cast<int>(input->data_type());
  const int ret = split_func(input_ptr, output_ptrs.data(), static_cast<int>(out_tensors_.size()), axis_,
                             input_shape_.data(), static_cast<int>(input_shape_.size()), split_sizes_.data(),
                             static_cast<unsigned int>(core_mask_), dtype, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Split, DSPKernelCreator<SplitDSPKernel>)
#endif
}  // namespace mindspore::kernel
