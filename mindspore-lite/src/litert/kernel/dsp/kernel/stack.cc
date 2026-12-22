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

#include "src/litert/kernel/dsp/kernel/stack.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/stack_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Stack;

namespace mindspore::kernel {
namespace {
constexpr size_t kFirstInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr int kInsertedAxisCount = 1;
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

// Whether every tensor carries a shape the checks below can index; a graph still guessing hands out a negative
// dimension. A rank-zero shape and a zero extent are settled shapes: the checks below are what refuse them,
// rather than the wait for a later Prepare.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    if (tensor == nullptr) {
      return true;
    }
    const auto &shape = tensor->shape();
    return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim < 0; }) != shape.end();
  });
  return guessing == tensors.end();
}
}  // namespace

int StackDSPKernel::Prepare() {
  // DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
  // DSPKernel::ReSize only re-runs Prepare, so the contract is settled here once the shapes are final. An
  // unsettled graph holds nothing to settle or refuse, and is left to the next Prepare and to Run.
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int StackDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Stack kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.empty()) {
    MS_LOG(ERROR) << "Stack expects at least " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Stack expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *first = in_tensors_[kFirstInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (first == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "Stack first input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = first->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "Stack unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != data_type) {
    MS_LOG(ERROR) << "Stack output dtype " << static_cast<int>(output->data_type()) << " against the input dtype "
                  << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < in_tensors_.size(); ++i) {
    const auto *input = in_tensors_[i];
    if (input == nullptr) {
      MS_LOG(ERROR) << "Stack input " << i << " is null.";
      return RET_ERROR;
    }
    if (input->data_type() != data_type) {
      MS_LOG(ERROR) << "Stack input " << i << " dtype " << static_cast<int>(input->data_type())
                    << " against the first input dtype " << static_cast<int>(data_type) << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int StackDSPKernel::ResolveGeometry() {
  const auto *first = in_tensors_[kFirstInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  const auto &shape = first->shape();
  if (!HasPositiveDims(shape)) {
    MS_LOG(ERROR) << "Stack input holds a non-positive or empty shape.";
    return RET_ERROR;
  }
  const auto rank = static_cast<int>(shape.size());
  const auto *param = reinterpret_cast<const StackParameter *>(op_parameter_);
  int axis = param->axis_;
  if (axis < 0) {
    axis += rank + kInsertedAxisCount;
  }
  if (axis < 0 || axis > rank) {
    MS_LOG(ERROR) << "Stack axis " << param->axis_ << " is outside the output rank " << (rank + kInsertedAxisCount)
                  << ".";
    return RET_ERROR;
  }
  for (size_t i = 1; i < in_tensors_.size(); ++i) {
    if (in_tensors_[i]->shape() != shape) {
      MS_LOG(ERROR) << "Stack input " << i << " does not have the shape of the first input.";
      return RET_ERROR;
    }
  }
  const auto elements = first->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "Stack input holds " << elements << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  const auto &out_shape = output->shape();
  if (static_cast<int>(out_shape.size()) != rank + kInsertedAxisCount) {
    MS_LOG(ERROR) << "Stack output has rank " << out_shape.size() << " against " << (rank + kInsertedAxisCount) << ".";
    return RET_ERROR;
  }
  for (int dim = 0; dim <= rank; ++dim) {
    const int expected = (dim == axis) ? static_cast<int>(in_tensors_.size())
                                       : shape[static_cast<size_t>(dim < axis ? dim : dim - kInsertedAxisCount)];
    if (out_shape[static_cast<size_t>(dim)] != expected) {
      MS_LOG(ERROR) << "Stack output dimension " << dim << " is " << out_shape[static_cast<size_t>(dim)]
                    << " against the stacked " << expected << ".";
      return RET_ERROR;
    }
  }
  const auto out_elements = output->ElementsNum();
  if (out_elements != elements * static_cast<int64_t>(in_tensors_.size()) || out_elements > kMaxElements) {
    MS_LOG(ERROR) << "Stack output holds " << out_elements << " elements against " << elements << " per input and "
                  << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  input_shape_.assign(shape.begin(), shape.end());
  axis_ = axis;
  return RET_OK;
}

int StackDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveGeometry();
}

int StackDSPKernel::Run() {
  // Checked again: a graph whose output shape was unknown at creation never reached CheckSpecs, and a resized
  // graph may skip Prepare.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Stack DSP allocator is null.";
    return RET_ERROR;
  }
  if (input_ptrs_.size() != in_tensors_.size()) {
    input_ptrs_.resize(in_tensors_.size());
  }
  for (size_t i = 0; i < in_tensors_.size(); ++i) {
    const auto *input = in_tensors_[i];
    if (input->data() == nullptr) {
      MS_LOG(ERROR) << "Stack input " << i << " data is null.";
      return RET_ERROR;
    }
    input_ptrs_[i] = allocator->GetDeviceMemPtr(input->data());
    if (input_ptrs_[i] == 0) {
      MS_LOG(ERROR) << "Stack input " << i << " device ptr is null.";
      return RET_ERROR;
    }
  }
  const auto *output = out_tensors_[kOutputIdx];
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "Stack output data is null.";
    return RET_ERROR;
  }
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_ptr == 0) {
    MS_LOG(ERROR) << "Stack output device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(in_tensors_[kFirstInputIdx]->data_type());
  const int ret = stack_func(input_ptrs_.data(), static_cast<int>(in_tensors_.size()), axis_, input_shape_.data(),
                             static_cast<int>(input_shape_.size()), out_ptr, static_cast<unsigned int>(core_mask_),
                             dtype, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Stack, DSPKernelCreator<StackDSPKernel>)
#endif
}  // namespace mindspore::kernel
