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

#include "src/litert/kernel/dsp/kernel/tensor_list_set_item.h"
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
using mindspore::schema::PrimitiveType_TensorListSetItem;

namespace mindspore::kernel {
namespace {
constexpr size_t kListIdx = 0;
constexpr size_t kIndexIdx = 1;
constexpr size_t kValueIdx = 2;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr int64_t kIndexCount = 1;

bool IsIndexDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }

// An uninitialised list (zero entries) grows to hold the value as its only entry, matching the CPU
// kernel; every other list keeps its entry count.
int OutputListSize(const lite::TensorList *input) {
  const int size = static_cast<int>(input->ElementsNum());
  return size == 0 ? 1 : size;
}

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

int TensorListSetItemDSPKernel::CheckSpecs() { return CheckContract(false); }

int TensorListSetItemDSPKernel::CheckContract(bool require_data) const {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckParameter() != RET_OK) {
    return RET_ERROR;
  }
  return CheckOperands(require_data);
}

int TensorListSetItemDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "TensorListSetItem expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TensorListSetItem expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kListIdx] == nullptr || in_tensors_[kIndexIdx] == nullptr || in_tensors_[kValueIdx] == nullptr ||
      out_tensors_[kOutputIdx] == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem tensor is null.";
    return RET_ERROR;
  }
  if (in_tensors_[kListIdx]->data_type() != kObjectTypeTensorType ||
      out_tensors_[kOutputIdx]->data_type() != kObjectTypeTensorType) {
    MS_LOG(ERROR) << "TensorListSetItem input0 and output must be TensorList.";
    return RET_ERROR;
  }
  if (in_tensors_[kListIdx] == out_tensors_[kOutputIdx]) {
    // The output list is filled from the input entries, so it needs a storage of its own; an in-place
    // node stays on the CPU.
    MS_LOG(ERROR) << "TensorListSetItem output must be a TensorList of its own.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::CheckParameter() const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem parameter is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(static_cast<TypeId>(param_->element_dtype_))) {
    MS_LOG(ERROR) << "TensorListSetItem element dtype " << param_->element_dtype_ << " has no DSP kernel.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::CheckOperands(bool require_data) const {
  auto *list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *index = in_tensors_[kIndexIdx];
  const auto *value = in_tensors_[kValueIdx];
  const auto element_dtype = static_cast<TypeId>(param_->element_dtype_);
  if (value->data_type() != element_dtype) {
    MS_LOG(ERROR) << "TensorListSetItem value dtype " << value->data_type() << " does not match the list element "
                  << "dtype " << param_->element_dtype_ << ".";
    return RET_ERROR;
  }
  if (!IsIndexDtype(index->data_type()) || index->ElementsNum() != kIndexCount) {
    MS_LOG(ERROR) << "TensorListSetItem index must be a single int32 value.";
    return RET_ERROR;
  }
  // The CPU infer takes the element dtype from the value, so a list whose element dtype was never set (an
  // uninitialised list) or still says kTypeUnknown is accepted and takes the value's dtype.
  if (list->tensors_data_type() != kTypeUnknown && list->tensors_data_type() != element_dtype) {
    MS_LOG(ERROR) << "TensorListSetItem list element dtype " << list->tensors_data_type() << " differs from "
                  << param_->element_dtype_ << ".";
    return RET_ERROR;
  }
  if (CheckElementShape(list, value) != RET_OK) {
    return RET_ERROR;
  }
  if (CheckEntries(list, index, value, require_data) != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::CheckElementShape(lite::TensorList *list, const lite::Tensor *value) const {
  // Mirrors TensorList::IsCompatibleShape: an unset element shape accepts the value's shape, and an
  // established one has to agree on every dimension that is not -1.
  const auto element_shape = list->element_shape();
  if (element_shape.empty() && list->tensors().empty()) {
    return RET_OK;
  }
  const auto value_shape = value->shape();
  if (element_shape.size() != value_shape.size()) {
    MS_LOG(ERROR) << "TensorListSetItem value rank " << value_shape.size() << " does not match the list element "
                  << "shape rank " << element_shape.size() << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < value_shape.size(); ++i) {
    if (element_shape[i] >= 0 && value_shape[i] >= 0 && element_shape[i] != value_shape[i]) {
      MS_LOG(ERROR) << "TensorListSetItem value dim " << i << " is " << value_shape[i] << " against the list "
                    << "element shape dim " << element_shape[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::CheckEntries(lite::TensorList *list, const lite::Tensor *index,
                                             const lite::Tensor *value, bool require_data) const {
  const int list_size = static_cast<int>(list->ElementsNum());
  if (list_size < 0 || static_cast<int>(list->tensors().size()) != list_size) {
    MS_LOG(ERROR) << "TensorListSetItem list holds " << list_size << " elements but has " << list->tensors().size()
                  << " tensors.";
    return RET_ERROR;
  }
  if (value->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "TensorListSetItem value holds " << value->ElementsNum() << " elements.";
    return RET_ERROR;
  }
  const auto element_dtype = static_cast<TypeId>(param_->element_dtype_);
  for (int i = 0; i < list_size; ++i) {
    const auto *tensor = list->GetTensor(i);
    if (tensor == nullptr || tensor->data_type() != element_dtype) {
      MS_LOG(ERROR) << "TensorListSetItem list element " << i << " does not match the list element dtype.";
      return RET_ERROR;
    }
    if (require_data && tensor->data() == nullptr) {
      MS_LOG(ERROR) << "TensorListSetItem list element " << i << " has no data.";
      return RET_ERROR;
    }
  }
  if (require_data && value->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem value data is null.";
    return RET_ERROR;
  }
  if (require_data) {
    // The index value is only read once the runtime has filled the tensor; at creation time the
    // buffer can hold stale bytes, so only Run()'s re-check validates the value.
    int index_value = 0;
    if (ReadIndex(&index_value) != RET_OK || CheckIndex(index_value) != RET_OK) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::ReadIndex(int *index) const {
  const auto *tensor = in_tensors_[kIndexIdx];
  if (tensor->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem index data is null.";
    return RET_ERROR;
  }
  *index = *reinterpret_cast<const int32_t *>(tensor->data());
  return RET_OK;
}

int TensorListSetItemDSPKernel::CheckIndex(int index) const {
  auto *list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  // An uninitialised list (zero entries) grows to a single entry holding the value at index 0, matching
  // TensorListSetItemCPUKernel / TensorListSetItemInferShape.
  const int allowed = OutputListSize(list);
  if (index < 0 || index >= allowed) {
    MS_LOG(ERROR) << "TensorListSetItem index " << index << " is outside [0, " << allowed << ").";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::BuildOutputShapes(lite::TensorList *input, const lite::Tensor *value, int index,
                                                  std::vector<std::vector<int>> *tensor_shapes) const {
  const bool empty_input = input->ElementsNum() == 0;
  const int list_size = OutputListSize(input);
  tensor_shapes->resize(static_cast<size_t>(list_size));
  for (int i = 0; i < list_size; ++i) {
    const auto *src = empty_input || i == index ? value : input->GetTensor(i);
    if (src == nullptr) {
      MS_LOG(ERROR) << "TensorListSetItem source entry " << i << " is null.";
      return RET_ERROR;
    }
    (*tensor_shapes)[static_cast<size_t>(i)] = src->shape();
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::PlanOutput(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                           lite::TensorList *input, const lite::Tensor *value, int index) const {
  auto *output = reinterpret_cast<lite::TensorList *>(out_tensors_[kOutputIdx]);
  if (output == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem output is null.";
    return RET_ERROR;
  }
  const int list_size = OutputListSize(input);
  const auto element_dtype = static_cast<TypeId>(param_->element_dtype_);
  std::vector<std::vector<int>> tensor_shapes;
  if (BuildOutputShapes(input, value, index, &tensor_shapes) != RET_OK) {
    return RET_ERROR;
  }
  bool reusable = static_cast<int>(output->tensors().size()) == list_size;
  for (int i = 0; reusable && i < list_size; ++i) {
    const auto *tensor = output->GetTensor(i);
    reusable = tensor != nullptr && tensor->data_type() == element_dtype && tensor->data() != nullptr &&
               tensor->shape() == tensor_shapes[static_cast<size_t>(i)] && allocator->HasDeviceMemPtr(tensor->data());
  }
  if (!reusable) {
    output->set_shape(std::vector<int>{list_size});
    if (output->MallocTensorListData(element_dtype, tensor_shapes) != RET_OK) {
      MS_LOG(ERROR) << "TensorListSetItem failed to allocate the list tensors.";
      return RET_ERROR;
    }
    // The sub-tensors must live in the DSP allocator so their device pointers can be handed to the device;
    // MallocTensorListData does not attach the list allocator to freshly created elements.
    if (output->MallocData(allocator) != RET_OK) {
      MS_LOG(ERROR) << "TensorListSetItem failed to allocate data for the list tensors.";
      return RET_ERROR;
    }
  }
  // element_shape follows the CPU kernel: a list whose element shape was unset and whose first entry is
  // being set takes the value's shape; otherwise the list keeps its element shape.
  const auto &input_element_shape = input->element_shape();
  output->set_element_shape(input_element_shape.empty() && index == 0 ? value->shape() : input_element_shape);
  output->set_shape(std::vector<int>{list_size});
  output->set_tensors_data_type(element_dtype);
  return RET_OK;
}

int TensorListSetItemDSPKernel::CollectDeviceArrays(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                                    lite::TensorList *output, std::vector<uint64_t> *in_ptrs,
                                                    std::vector<uint64_t> *out_ptrs) const {
  auto *input = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const bool empty_input = input->ElementsNum() == 0;
  const int list_size = OutputListSize(input);
  in_ptrs->assign(static_cast<size_t>(list_size), 0);
  out_ptrs->assign(static_cast<size_t>(list_size), 0);
  for (int i = 0; i < list_size; ++i) {
    const auto *src = empty_input ? nullptr : input->GetTensor(i);
    const auto *dst = output->GetTensor(i);
    if (dst == nullptr || dst->data() == nullptr) {
      MS_LOG(ERROR) << "TensorListSetItem output element " << i << " is null or has no data.";
      return RET_ERROR;
    }
    // The entry at `index` is copied from the wrapper's in_item pointer, and a zero-entry list has no
    // input entries at all; every other slot copies from the input entry. The wrapper packs all slots
    // into one pointer array, so the unused slot holds a valid address instead of a null one.
    const auto *slot_src = src != nullptr ? src : dst;
    if (slot_src->data() == nullptr) {
      MS_LOG(ERROR) << "TensorListSetItem input element " << i << " has no data.";
      return RET_ERROR;
    }
    const uint64_t src_ptr = allocator->GetDeviceMemPtr(slot_src->data());
    const uint64_t dst_ptr = allocator->GetDeviceMemPtr(dst->data());
    if (src_ptr == 0 || dst_ptr == 0) {
      MS_LOG(ERROR) << "TensorListSetItem element " << i << " has no device ptr.";
      return RET_ERROR;
    }
    (*in_ptrs)[static_cast<size_t>(i)] = src_ptr;
    (*out_ptrs)[static_cast<size_t>(i)] = dst_ptr;
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::BuildCopySizes(lite::TensorList *input, const lite::Tensor *value, int index,
                                               std::vector<int> *copy_sizes) const {
  const bool empty_input = input->ElementsNum() == 0;
  const int list_size = OutputListSize(input);
  const size_t element_size = lite::DataTypeSize(static_cast<TypeId>(param_->element_dtype_));
  copy_sizes->assign(static_cast<size_t>(list_size), 0);
  for (int i = 0; i < list_size; ++i) {
    const auto *src = empty_input || i == index ? value : input->GetTensor(i);
    const int64_t bytes = src->ElementsNum() * static_cast<int64_t>(element_size);
    if (bytes <= 0 || bytes > INT_MAX) {
      MS_LOG(ERROR) << "TensorListSetItem element " << i << " byte size " << bytes << " is invalid.";
      return RET_ERROR;
    }
    (*copy_sizes)[static_cast<size_t>(i)] = static_cast<int>(bytes);
  }
  return RET_OK;
}

int TensorListSetItemDSPKernel::Run() {
  if (CheckContract(true) != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TensorListSetItem allocator is null.";
    return RET_ERROR;
  }
  auto *input = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *value = in_tensors_[kValueIdx];
  int index = 0;
  if (ReadIndex(&index) != RET_OK || CheckIndex(index) != RET_OK) {
    return RET_ERROR;
  }
  if (PlanOutput(allocator, input, value, index) != RET_OK) {
    return RET_ERROR;
  }
  auto *output = reinterpret_cast<lite::TensorList *>(out_tensors_[kOutputIdx]);
  std::vector<uint64_t> in_ptrs;
  std::vector<uint64_t> out_ptrs;
  if (CollectDeviceArrays(allocator, output, &in_ptrs, &out_ptrs) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t value_device_ptr = allocator->GetDeviceMemPtr(value->data());
  if (value_device_ptr == 0) {
    MS_LOG(ERROR) << "TensorListSetItem value device ptr is null.";
    return RET_ERROR;
  }
  std::vector<int> copy_sizes;
  if (BuildCopySizes(input, value, index, &copy_sizes) != RET_OK) {
    return RET_ERROR;
  }
  const int list_size = static_cast<int>(copy_sizes.size());
  const int ret = tensor_list_set_item_func(in_ptrs.data(), value_device_ptr, out_ptrs.data(), index, list_size,
                                            copy_sizes.data(), static_cast<unsigned int>(core_mask_),
                                            param_->element_dtype_, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "TensorListSetItem run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_TensorListSetItem, DSPKernelCreator<TensorListSetItemDSPKernel>)
#endif
}  // namespace mindspore::kernel
