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

#include "src/litert/kernel/dsp/kernel/tensor_list_from_tensor.h"
#include <climits>
#include <cstdint>
#include <memory>
#include <vector>
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"
#include "src/tensorlist.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_TensorListFromTensor;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kShapeIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kShapeRank = 1;

bool IsShapeDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }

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
}  // namespace

int TensorListFromTensorDSPKernel::CheckSpecs() { return CheckContract(false); }

int TensorListFromTensorDSPKernel::CheckContract(bool require_data) const {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckParameter() != RET_OK) {
    return RET_ERROR;
  }
  return CheckOperands(require_data);
}

int TensorListFromTensorDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "TensorListFromTensor expects " << kInputTensorCount << " inputs, got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TensorListFromTensor expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kInputIdx] == nullptr || in_tensors_[kShapeIdx] == nullptr || out_tensors_[kOutputIdx] == nullptr) {
    MS_LOG(ERROR) << "TensorListFromTensor tensor is null.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != kObjectTypeTensorType) {
    MS_LOG(ERROR) << "TensorListFromTensor output must be a TensorList.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListFromTensorDSPKernel::CheckParameter() const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "TensorListFromTensor parameter is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(static_cast<TypeId>(param_->element_dtype_))) {
    MS_LOG(ERROR) << "TensorListFromTensor element dtype " << param_->element_dtype_ << " has no DSP kernel.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListFromTensorDSPKernel::CheckShapeMetadata(const lite::Tensor *shape) const {
  if (!IsShapeDtype(shape->data_type()) || shape->shape().size() != kShapeRank) {
    MS_LOG(ERROR) << "TensorListFromTensor element_shape must be a one-dimensional int32 tensor.";
    return RET_ERROR;
  }
  const int64_t dims = shape->ElementsNum();
  // An empty element_shape (a scalar slice) has no data buffer to read dims from, so it stays on the CPU;
  // accepting it here would pass creation and fail every run.
  if (dims <= 0 || dims > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "TensorListFromTensor element_shape holds " << dims << " dims, outside the range.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListFromTensorDSPKernel::CheckShapeValues(const lite::Tensor *input, const lite::Tensor *shape) const {
  const auto input_shape = input->shape();
  const int64_t element_dims = static_cast<int64_t>(input_shape.size()) - 1;
  if (element_dims != shape->ElementsNum()) {
    MS_LOG(ERROR) << "TensorListFromTensor element_shape holds " << shape->ElementsNum() << " dims against the input's "
                  << element_dims << " trailing dims.";
    return RET_ERROR;
  }
  const auto *shape_data = reinterpret_cast<const int32_t *>(shape->data());
  for (int64_t i = 0; i < element_dims; ++i) {
    const int dim = input_shape[static_cast<size_t>(i) + 1];
    if (shape_data[i] >= 0 && dim >= 0 && shape_data[i] != dim) {
      MS_LOG(ERROR) << "TensorListFromTensor input axis " << (i + 1) << " is " << dim << " against element_shape[" << i
                    << "] = " << shape_data[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListFromTensorDSPKernel::CheckOperands(bool require_data) const {
  const auto *input = in_tensors_[kInputIdx];
  const auto *shape = in_tensors_[kShapeIdx];
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype) || static_cast<TypeId>(param_->element_dtype_) != dtype) {
    MS_LOG(ERROR) << "TensorListFromTensor input dtype " << dtype << " does not match the element dtype "
                  << param_->element_dtype_ << ".";
    return RET_ERROR;
  }
  if (CheckShapeMetadata(shape) != RET_OK) {
    return RET_ERROR;
  }
  const auto input_shape = input->shape();
  if (input_shape.size() < kShapeRank || input_shape[0] <= 0) {
    MS_LOG(ERROR) << "TensorListFromTensor input must have a positive axis 0; got rank " << input_shape.size() << ".";
    return RET_ERROR;
  }
  const int dim0 = input_shape[0];
  if (shape->data() != nullptr && CheckShapeValues(input, shape) != RET_OK) {
    return RET_ERROR;
  }
  // Only the create-time shape comes from the model; after a run this output carries the shape the kernel wrote
  // itself, so the comparison is not repeated at run time (a later run may slice a different count).
  const auto output_shape = out_tensors_[kOutputIdx]->shape();
  if (!require_data && output_shape.size() == 1 && output_shape[0] != -1 && output_shape[0] != dim0) {
    MS_LOG(ERROR) << "TensorListFromTensor output list shape holds " << output_shape[0] << " against " << dim0
                  << " elements.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListFromTensorDSPKernel::ValidateSlicing(int *slice_count, int *slice_elements) const {
  const auto *input = in_tensors_[kInputIdx];
  if (input->data() == nullptr || in_tensors_[kShapeIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListFromTensor input data is null.";
    return RET_ERROR;
  }
  const int dim0 = input->shape()[0];
  const int64_t total_elements = input->ElementsNum();
  if (total_elements <= 0 || total_elements > INT32_MAX || total_elements % dim0 != 0) {
    MS_LOG(ERROR) << "TensorListFromTensor input holds " << total_elements << " elements, not divisible by axis 0 "
                  << dim0 << " or beyond the device's int range.";
    return RET_ERROR;
  }
  const int64_t elements = total_elements / dim0;
  const uint64_t bytes = static_cast<uint64_t>(elements) * lite::DataTypeSize(input->data_type());
  if (elements > INT32_MAX || bytes > dsp_runtime_->GetMaxAllocSize()) {
    MS_LOG(ERROR) << "TensorListFromTensor slice of " << elements << " elements (" << bytes
                  << " bytes) exceeds the device limit.";
    return RET_ERROR;
  }
  // dim0 drives one host sub-tensor slot and one device slice pointer per element; bound it by the host
  // per-slice cost so a large value is refused instead of aborting on allocation.
  const uint64_t max_slices = dsp_runtime_->GetMaxAllocSize() / sizeof(lite::Tensor);
  if (static_cast<uint64_t>(dim0) > max_slices) {
    MS_LOG(ERROR) << "TensorListFromTensor slice count " << dim0 << " exceeds limit " << max_slices << ".";
    return RET_ERROR;
  }
  *slice_count = dim0;
  *slice_elements = static_cast<int>(elements);
  return RET_OK;
}

int TensorListFromTensorDSPKernel::PlanOutput(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                              const std::vector<int> &element_shape, int slice_count,
                                              int slice_elements) const {
  auto *output = reinterpret_cast<lite::TensorList *>(out_tensors_[kOutputIdx]);
  if (output == nullptr) {
    MS_LOG(ERROR) << "TensorListFromTensor output is null.";
    return RET_ERROR;
  }
  const auto &input_shape = in_tensors_[kInputIdx]->shape();
  // Sub-tensor shapes come from the input's trailing dims the same way shape inference builds them.
  const std::vector<int> tensor_shape(input_shape.begin() + 1, input_shape.end());
  bool allocated = static_cast<int>(output->tensors().size()) == slice_count;
  for (int i = 0; allocated && i < slice_count; ++i) {
    const auto *tensor = output->GetTensor(i);
    allocated = tensor != nullptr && tensor->data() != nullptr && tensor->shape() == tensor_shape &&
                tensor->ElementsNum() == slice_elements && allocator->HasDeviceMemPtr(tensor->data());
  }
  if (!allocated) {
    output->set_shape(std::vector<int>{slice_count});
    const std::vector<std::vector<int>> tensor_shapes(static_cast<size_t>(slice_count), tensor_shape);
    if (output->MallocTensorListData(static_cast<TypeId>(param_->element_dtype_), tensor_shapes) != RET_OK) {
      MS_LOG(ERROR) << "TensorListFromTensor failed to allocate the list tensors.";
      return RET_ERROR;
    }
    // The sub-tensors must live in the DSP allocator so their device pointers can be handed to the device;
    // MallocTensorListData does not attach the list allocator to freshly created elements.
    if (output->MallocData(allocator) != RET_OK) {
      MS_LOG(ERROR) << "TensorListFromTensor failed to allocate data for the list tensors.";
      return RET_ERROR;
    }
  }
  output->set_element_shape(element_shape);
  output->set_shape(std::vector<int>{slice_count});
  output->set_tensors_data_type(static_cast<TypeId>(param_->element_dtype_));
  return RET_OK;
}

int TensorListFromTensorDSPKernel::CollectSlicePtrs(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                                    std::vector<uint64_t> *ptrs) const {
  auto *output = reinterpret_cast<lite::TensorList *>(out_tensors_[kOutputIdx]);
  ptrs->assign(output->tensors().size(), 0);
  for (size_t i = 0; i < output->tensors().size(); ++i) {
    const auto *tensor = output->GetTensor(static_cast<int>(i));
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "TensorListFromTensor output element " << i << " is null or has no data.";
      return RET_ERROR;
    }
    const uint64_t ptr = allocator->GetDeviceMemPtr(tensor->data());
    if (ptr == 0) {
      MS_LOG(ERROR) << "TensorListFromTensor output element " << i << " has no device ptr.";
      return RET_ERROR;
    }
    (*ptrs)[i] = ptr;
  }
  return RET_OK;
}

int TensorListFromTensorDSPKernel::Run() {
  if (CheckContract(true) != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TensorListFromTensor DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TensorListFromTensor allocator is null.";
    return RET_ERROR;
  }
  int slice_count = 0;
  int slice_elements = 0;
  if (ValidateSlicing(&slice_count, &slice_elements) != RET_OK) {
    return RET_ERROR;
  }
  const auto *shape_data = reinterpret_cast<const int32_t *>(in_tensors_[kShapeIdx]->data());
  const std::vector<int> element_shape(shape_data, shape_data + in_tensors_[kShapeIdx]->ElementsNum());
  if (PlanOutput(allocator, element_shape, slice_count, slice_elements) != RET_OK) {
    return RET_ERROR;
  }
  std::vector<uint64_t> slice_ptrs;
  if (CollectSlicePtrs(allocator, &slice_ptrs) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t input_device_ptr = allocator->GetDeviceMemPtr(in_tensors_[kInputIdx]->data());
  if (input_device_ptr == 0) {
    MS_LOG(ERROR) << "TensorListFromTensor input device ptr is null.";
    return RET_ERROR;
  }
  std::vector<int> input_shape = in_tensors_[kInputIdx]->shape();
  const int ret = tensorlist_from_tensor_func(
    input_device_ptr, input_shape.data(), static_cast<int>(input_shape.size()), slice_ptrs.data(), slice_count,
    static_cast<int>(in_tensors_[kInputIdx]->ElementsNum()), static_cast<unsigned int>(core_mask_),
    param_->element_dtype_, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "TensorListFromTensor run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_TensorListFromTensor, DSPKernelCreator<TensorListFromTensorDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TensorListFromTensor, DSPKernelCreator<TensorListFromTensorDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_TensorListFromTensor,
           DSPKernelCreator<TensorListFromTensorDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_TensorListFromTensor,
           DSPKernelCreator<TensorListFromTensorDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_TensorListFromTensor,
           DSPKernelCreator<TensorListFromTensorDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_TensorListFromTensor, DSPKernelCreator<TensorListFromTensorDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_TensorListFromTensor,
           DSPKernelCreator<TensorListFromTensorDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_TensorListFromTensor,
           DSPKernelCreator<TensorListFromTensorDSPKernel>)
#endif
}  // namespace mindspore::kernel
