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
#include "src/litert/kernel/dsp/kernel/tensor_list_stack.h"
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>
#include "armc/include/operator.h"
#include "src/common/utils.h"
#include "src/litert/kernel_registry.h"
#include "src/tensorlist.h"
using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_TensorListStack;
namespace mindspore::kernel {
namespace {
constexpr size_t kListIdx = 0;
constexpr size_t kShapeIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kShapeRank = 1;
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

bool IsShapeSafe(const std::vector<int> &shape) {
  if (shape.empty() || shape.size() > MAX_SHAPE_SIZE) {
    return false;
  }
  int64_t elements = 1;
  for (const int dim : shape) {
    if (dim <= 0 || elements > INT_MAX / dim) {
      return false;
    }
    elements *= dim;
  }
  return elements <= INT_MAX;
}

bool IsIntShapeDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }
}  // namespace

int TensorListStackDSPKernel::ValidateTensorsAndMetadata() const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "TensorListStack param is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount || out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TensorListStack expects two inputs and one output.";
    return RET_ERROR;
  }
  auto *input_list = in_tensors_[kListIdx];
  const auto *element_shape = in_tensors_[kShapeIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input_list == nullptr || element_shape == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "TensorListStack input or output tensor is null.";
    return RET_ERROR;
  }
  if (input_list->data_type() != kObjectTypeTensorType) {
    MS_LOG(ERROR) << "TensorListStack input0 must be TensorList.";
    return RET_ERROR;
  }
  auto *tensor_list = reinterpret_cast<lite::TensorList *>(input_list);
  const auto dtype = tensor_list->tensors_data_type();
  if (!IsSupportedDtype(dtype) || output->data_type() != dtype) {
    MS_LOG(ERROR) << "TensorListStack unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const int tensor_num = static_cast<int>(tensor_list->ElementsNum());
  if (tensor_num <= 0 || tensor_list->tensors().size() != static_cast<size_t>(tensor_num)) {
    MS_LOG(ERROR) << "TensorListStack tensor num is invalid.";
    return RET_ERROR;
  }
  if (param_->num_element_ >= 0 && param_->num_element_ != tensor_num) {
    MS_LOG(ERROR) << "TensorListStack num_elements mismatch.";
    return RET_ERROR;
  }
  if (param_->element_dtype_ != kTypeUnknown && static_cast<TypeId>(param_->element_dtype_) != dtype) {
    MS_LOG(ERROR) << "TensorListStack element_dtype mismatch.";
    return RET_ERROR;
  }
  if (!IsIntShapeDtype(element_shape->data_type()) || element_shape->shape().size() != kShapeRank) {
    MS_LOG(ERROR) << "TensorListStack element shape tensor must be one-dimensional int32.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListStackDSPKernel::ValidateOutputShape(int *tensor_num, size_t *element_count) const {
  auto *tensor_list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *element_shape = in_tensors_[kShapeIdx];
  const auto *output = out_tensors_[kOutputIdx];
  const int num = static_cast<int>(tensor_list->ElementsNum());
  const auto output_shape = output->shape();
  if (!IsShapeSafe(output_shape) || output_shape[0] != num) {
    MS_LOG(ERROR) << "TensorListStack output shape is invalid.";
    return RET_ERROR;
  }
  size_t count = 1;
  for (size_t i = 1; i < output_shape.size(); ++i) {
    const int dim = output_shape[i];
    if (dim <= 0 || count > static_cast<size_t>(INT_MAX / dim)) {
      MS_LOG(ERROR) << "TensorListStack element shape is invalid.";
      return RET_ERROR;
    }
    count *= static_cast<size_t>(dim);
  }
  if (output->ElementsNum() != static_cast<int64_t>(num) * count) {
    MS_LOG(ERROR) << "TensorListStack output element num mismatch.";
    return RET_ERROR;
  }
  if (element_shape->ElementsNum() != static_cast<int64_t>(output_shape.size() - 1)) {
    MS_LOG(ERROR) << "TensorListStack element shape size mismatch.";
    return RET_ERROR;
  }
  if (element_shape->data() != nullptr) {
    const auto *shape_data = reinterpret_cast<const int32_t *>(element_shape->data());
    for (size_t i = 0; i < output_shape.size() - 1; ++i) {
      if (shape_data[i] != output_shape[i + 1]) {
        MS_LOG(ERROR) << "TensorListStack element shape value mismatch.";
        return RET_ERROR;
      }
    }
  }
  *tensor_num = num;
  *element_count = count;
  return RET_OK;
}

int TensorListStackDSPKernel::ValidateElements(int tensor_num, size_t element_count) const {
  auto *tensor_list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto dtype = tensor_list->tensors_data_type();
  for (int i = 0; i < tensor_num; ++i) {
    const auto *tensor = tensor_list->GetTensor(i);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "TensorListStack element tensor is null.";
      return RET_ERROR;
    }
    if (tensor->data_type() != kTypeUnknown &&
        (tensor->data_type() != dtype || tensor->ElementsNum() != static_cast<int64_t>(element_count))) {
      MS_LOG(ERROR) << "TensorListStack element tensor dtype or element num mismatch.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListStackDSPKernel::ValidateContract() const {
  if (ValidateTensorsAndMetadata() != RET_OK) {
    return RET_ERROR;
  }
  int tensor_num = 0;
  size_t element_count = 0;
  if (ValidateOutputShape(&tensor_num, &element_count) != RET_OK) {
    return RET_ERROR;
  }
  return ValidateElements(tensor_num, element_count);
}

int TensorListStackDSPKernel::CheckRunPreconditions() const {
  if (ValidateContract() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TensorListStackDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto *tensor_list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *output = out_tensors_[kOutputIdx];
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListStack output data is null.";
    return RET_ERROR;
  }
  for (int i = 0; i < static_cast<int>(tensor_list->ElementsNum()); ++i) {
    const auto *tensor = tensor_list->GetTensor(i);
    if (tensor->data_type() != kTypeUnknown && tensor->data() == nullptr) {
      MS_LOG(ERROR) << "TensorListStack element tensor data is null.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListStackDSPKernel::CheckSpecs() { return ValidateContract(); }

int TensorListStackDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto *tensor_list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TensorListStackDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const int tensor_num = static_cast<int>(tensor_list->ElementsNum());
  const auto dtype = tensor_list->tensors_data_type();
  const size_t element_count = static_cast<size_t>(output->ElementsNum()) / static_cast<size_t>(tensor_num);
  const size_t element_size = lite::DataTypeSize(dtype);
  std::vector<int32_t> element_nums(tensor_num);
  std::vector<int32_t> type_sizes(tensor_num);
  std::vector<uint64_t> data_ptrs(tensor_num);
  std::vector<void *> temp_buffers;
  const auto release_temps = [&allocator, &temp_buffers]() {
    for (auto *buffer : temp_buffers) {
      allocator->Free(buffer);
    }
  };
  bool has_unknown = false;
  for (int i = 0; i < tensor_num; ++i) {
    const auto *tensor = tensor_list->GetTensor(i);
    if (tensor->data_type() == kTypeUnknown) {
      element_nums[i] = static_cast<int32_t>(element_count);
      type_sizes[i] = 0;
      data_ptrs[i] = 0;
      has_unknown = true;
      continue;
    }
    element_nums[i] = static_cast<int32_t>(tensor->ElementsNum());
    type_sizes[i] = static_cast<int32_t>(element_size);
    if (allocator->HasDeviceMemPtr(tensor->data())) {
      data_ptrs[i] = allocator->GetDeviceMemPtr(tensor->data());
      continue;
    }
    const size_t bytes = tensor->Size();
    void *temp = allocator->Malloc(bytes);
    if (temp == nullptr) {
      release_temps();
      MS_LOG(ERROR) << "TensorListStack failed to upload element tensor.";
      return RET_ERROR;
    }
    std::memcpy(temp, tensor->data(), bytes);
    data_ptrs[i] = allocator->GetDeviceMemPtr(temp);
    if (data_ptrs[i] == 0) {
      allocator->Free(temp);
      release_temps();
      MS_LOG(ERROR) << "TensorListStack uploaded element device ptr is null.";
      return RET_ERROR;
    }
    temp_buffers.push_back(temp);
  }
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (output_ptr == 0) {
    release_temps();
    MS_LOG(ERROR) << "TensorListStack output device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t unknown_bytes =
    has_unknown ? static_cast<uint64_t>(element_count) * static_cast<uint64_t>(element_size) : 0;
  if (unknown_bytes > INT_MAX) {
    release_temps();
    MS_LOG(ERROR) << "TensorListStack unknown type offset exceeds int range.";
    return RET_ERROR;
  }
  const int unknown_type_offset = static_cast<int>(unknown_bytes);
  const auto host_address = [](const void *ptr) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)); };
  const int ret = tensorlist_stack_func(host_address(element_nums.data()), host_address(type_sizes.data()),
                                        host_address(data_ptrs.data()), output_ptr, tensor_num, unknown_type_offset,
                                        static_cast<unsigned int>(core_mask_), static_cast<int>(dtype),
                                        static_cast<int>(GetMemType()));
  release_temps();
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_TensorListStack, DSPKernelCreator<TensorListStackDSPKernel>)
#endif
}  // namespace mindspore::kernel
