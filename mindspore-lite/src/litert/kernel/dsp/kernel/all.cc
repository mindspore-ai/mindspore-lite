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

#include "src/litert/kernel/dsp/kernel/all.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_All;

namespace mindspore::kernel {
namespace {
constexpr int kUnitExtent = 1;
constexpr int kAllOuterSize = 1;
constexpr int kAllInnerSize = 1;
constexpr int64_t kAllOutputElements = 1;

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 ||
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

// Logical AND keeps the input width except for complex inputs, which the device reads as complex and
// writes as their float component type.
TypeId ExpectedOutDtype(TypeId dtype) {
  if (dtype == kNumberTypeComplex64) {
    return kNumberTypeFloat32;
  }
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeComplex128) {
    return kNumberTypeFloat64;
  }
#endif
  return dtype;
}

bool HasUnsettledDims(const std::vector<int> &shape) {
  return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim < 0; }) != shape.end();
}

// Whether every tensor carries a shape the checks can index; an unsettled graph still hands out -1.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    if (tensor == nullptr) {
      return true;
    }
    return HasUnsettledDims(tensor->shape());
  });
  return guessing == tensors.end();
}

bool HasPositiveExtents(const std::vector<int> &shape) {
  return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; }) == shape.end();
}

// A reduced All output is either a scalar or the input rank with every extent collapsed to one.
bool OutputShapeMatches(const std::vector<int> &in_shape, const std::vector<int> &out_shape) {
  if (out_shape.empty()) {
    return true;
  }
  if (out_shape.size() != in_shape.size()) {
    return false;
  }
  return std::all_of(out_shape.begin(), out_shape.end(), [](int dim) { return dim == kUnitExtent; });
}
}  // namespace

int AllDSPKernel::Prepare() {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "All dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "All allocator is null.";
    return RET_ERROR;
  }
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int AllDSPKernel::CheckSpecs() {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "All kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "All expects " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "All expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kAllInputIdx];
  const auto *output = out_tensors_[kAllOutputIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "All input or output tensor is null.";
    return RET_ERROR;
  }
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "All unsupported input data type " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  const auto expected_dtype = ExpectedOutDtype(dtype);
  if (output->data_type() != expected_dtype) {
    MS_LOG(ERROR) << "All output data type " << static_cast<int>(output->data_type()) << " against the "
                  << static_cast<int>(expected_dtype) << " the device writes for input data type "
                  << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  const auto in_shape = input->shape();
  const auto out_shape = output->shape();
  if (!HasPositiveExtents(in_shape)) {
    MS_LOG(ERROR) << "All input shape holds a non-positive extent.";
    return RET_ERROR;
  }
  if (input->ElementsNum() <= 0 || input->ElementsNum() > std::numeric_limits<int>::max()) {
    MS_LOG(ERROR) << "All input holds " << input->ElementsNum() << " elements, which the device range cannot hold.";
    return RET_ERROR;
  }
  if (output->ElementsNum() != kAllOutputElements) {
    MS_LOG(ERROR) << "All output holds " << output->ElementsNum() << " elements, which is not one value.";
    return RET_ERROR;
  }
  if (!OutputShapeMatches(in_shape, out_shape)) {
    MS_LOG(ERROR) << "All output shape does not keep the input rank with unit extents.";
    return RET_ERROR;
  }
  return RET_OK;
}

int AllDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_ != nullptr ? dsp_runtime_->GetAllocator() : nullptr;
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "All allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kAllInputIdx];
  const auto *output = out_tensors_[kAllOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "All input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "All device pointer is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int axis_size = static_cast<int>(input->ElementsNum());
  // The whole tensor is one reduction axis: outer=inner=1 collapses every element into the single value.
  const int ret = all_func(in_ptr, out_ptr, kAllOuterSize, kAllInnerSize, axis_size, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_All, DSPKernelCreator<AllDSPKernel>)
#endif
}  // namespace mindspore::kernel
