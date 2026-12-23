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

#include "src/litert/kernel/dsp/kernel/tensor_list_get_item.h"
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
using mindspore::schema::PrimitiveType_TensorListGetItem;

namespace mindspore::kernel {
namespace {
constexpr size_t kListIdx = 0;
constexpr size_t kIndexIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr int64_t kIndexCount = 1;

bool IsIndexDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }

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

int TensorListGetItemDSPKernel::CheckSpecs() { return CheckContract(false); }

int TensorListGetItemDSPKernel::CheckContract(bool require_data) const {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckParameter() != RET_OK) {
    return RET_ERROR;
  }
  return CheckOperands(require_data);
}

int TensorListGetItemDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "TensorListGetItem expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TensorListGetItem expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kListIdx] == nullptr || in_tensors_[kIndexIdx] == nullptr || out_tensors_[kOutputIdx] == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem tensor is null.";
    return RET_ERROR;
  }
  if (in_tensors_[kListIdx]->data_type() != kObjectTypeTensorType) {
    MS_LOG(ERROR) << "TensorListGetItem input0 must be a TensorList.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListGetItemDSPKernel::CheckParameter() const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem parameter is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(static_cast<TypeId>(param_->element_dtype_))) {
    MS_LOG(ERROR) << "TensorListGetItem element dtype " << param_->element_dtype_ << " has no DSP kernel.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListGetItemDSPKernel::CheckOperands(bool require_data) const {
  auto *list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *index = in_tensors_[kIndexIdx];
  const auto *output = out_tensors_[kOutputIdx];
  const auto element_dtype = static_cast<TypeId>(param_->element_dtype_);
  if (!IsSupportedDtype(output->data_type())) {
    MS_LOG(ERROR) << "TensorListGetItem output dtype " << output->data_type() << " has no DSP kernel.";
    return RET_ERROR;
  }
  // The device kernel is chosen from param_->element_dtype_ while the copy length comes from the output's
  // dtype, so the two have to agree; a mismatch would copy the wrong width.
  if (output->data_type() != element_dtype) {
    MS_LOG(ERROR) << "TensorListGetItem output dtype " << output->data_type() << " differs from the element dtype "
                  << param_->element_dtype_ << ".";
    return RET_ERROR;
  }
  if (!IsIndexDtype(index->data_type()) || index->ElementsNum() != kIndexCount) {
    MS_LOG(ERROR) << "TensorListGetItem index must be a single int32 value.";
    return RET_ERROR;
  }
  if (list->tensors_data_type() != kTypeUnknown && list->tensors_data_type() != element_dtype) {
    MS_LOG(ERROR) << "TensorListGetItem list element dtype " << list->tensors_data_type() << " differs from "
                  << param_->element_dtype_ << ".";
    return RET_ERROR;
  }
  if (output->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "TensorListGetItem output holds " << output->ElementsNum() << " elements.";
    return RET_ERROR;
  }
  if (require_data && output->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem output data is null.";
    return RET_ERROR;
  }
  if (require_data) {
    int index_value = 0;
    if (ReadIndex(&index_value) != RET_OK || CheckIndex(index_value) != RET_OK) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListGetItemDSPKernel::ReadIndex(int *index) const {
  const auto *tensor = in_tensors_[kIndexIdx];
  if (tensor->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem index data is null.";
    return RET_ERROR;
  }
  *index = *reinterpret_cast<const int32_t *>(tensor->data());
  return RET_OK;
}

int TensorListGetItemDSPKernel::CheckIndex(int index) const {
  auto *list = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const int list_size = static_cast<int>(list->ElementsNum());
  if (index < 0 || index >= list_size) {
    MS_LOG(ERROR) << "TensorListGetItem index " << index << " is outside [0, " << list_size << ").";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListGetItemDSPKernel::PrepareOutput(lite::TensorList *input, const lite::Tensor *output, int index) const {
  const auto *item = input->GetTensor(index);
  if (item == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem list entry " << index << " is null.";
    return RET_ERROR;
  }
  // An entry whose element type was never set has no shape to check; the device zeroes the output
  // instead of copying, matching the CPU kernel's kTypeUnknown path.
  if (item->data_type() == kTypeUnknown) {
    return RET_OK;
  }
  // The list's own dtype check allows kTypeUnknown (uninitialised list), so the selected entry's dtype
  // is validated here: the copy length is computed from the output dtype, and a narrower entry would
  // make the device read past its buffer while a wider one would leave the output tail unwritten.
  if (item->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "TensorListGetItem list entry dtype " << item->data_type() << " differs from the output dtype "
                  << output->data_type() << ".";
    return RET_ERROR;
  }
  const auto item_shape = item->shape();
  const auto output_shape = output->shape();
  if (item_shape.size() != output_shape.size()) {
    MS_LOG(ERROR) << "TensorListGetItem list entry rank " << item_shape.size() << " differs from the output rank "
                  << output_shape.size() << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < item_shape.size(); ++i) {
    if (item_shape[i] >= 0 && output_shape[i] >= 0 && item_shape[i] != output_shape[i]) {
      MS_LOG(ERROR) << "TensorListGetItem list entry axis " << i << " is " << item_shape[i] << " against the output's "
                    << output_shape[i] << ".";
      return RET_ERROR;
    }
  }
  if (item->ElementsNum() != output->ElementsNum()) {
    MS_LOG(ERROR) << "TensorListGetItem list entry holds " << item->ElementsNum() << " elements against the output's "
                  << output->ElementsNum() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListGetItemDSPKernel::ResolveDevicePtrs(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                                  lite::TensorList *input, const lite::Tensor *output, int index,
                                                  DevicePtrs *ptrs) const {
  const auto *item = input->GetTensor(index);
  if (item == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem list entry " << index << " is null.";
    return RET_ERROR;
  }
  ptrs->unknown_entry = item->data_type() == kTypeUnknown;
  if (!ptrs->unknown_entry && item->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem list entry " << index << " has no data.";
    return RET_ERROR;
  }
  ptrs->dst = allocator->GetDeviceMemPtr(output->data());
  if (ptrs->dst == 0) {
    MS_LOG(ERROR) << "TensorListGetItem output device ptr is null.";
    return RET_ERROR;
  }
  ptrs->src = 0;
  if (!ptrs->unknown_entry) {
    ptrs->src = allocator->GetDeviceMemPtr(item->data());
    if (ptrs->src == 0) {
      MS_LOG(ERROR) << "TensorListGetItem list entry device ptr is null.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListGetItemDSPKernel::Run() {
  if (CheckContract(true) != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TensorListGetItem allocator is null.";
    return RET_ERROR;
  }
  auto *input = reinterpret_cast<lite::TensorList *>(in_tensors_[kListIdx]);
  const auto *output = out_tensors_[kOutputIdx];
  int index = 0;
  if (ReadIndex(&index) != RET_OK || CheckIndex(index) != RET_OK) {
    return RET_ERROR;
  }
  if (PrepareOutput(input, output, index) != RET_OK) {
    return RET_ERROR;
  }
  DevicePtrs ptrs;
  if (ResolveDevicePtrs(allocator, input, output, index, &ptrs) != RET_OK) {
    return RET_ERROR;
  }
  const auto dtype = output->data_type();
  const int64_t bytes = output->ElementsNum() * static_cast<int64_t>(lite::DataTypeSize(dtype));
  if (bytes <= 0 || bytes > INT_MAX) {
    MS_LOG(ERROR) << "TensorListGetItem output byte size " << bytes << " is invalid.";
    return RET_ERROR;
  }
  // An unknown entry zeroes the output: the wrapper's data_type == 0 path writes zeros, and the length
  // is still the output's byte size.
  const int data_type = ptrs.unknown_entry ? 0 : static_cast<int>(dtype);
  const int ret = tensor_list_get_item_func(ptrs.src, ptrs.dst, data_type, static_cast<int>(bytes),
                                            static_cast<unsigned int>(core_mask_), param_->element_dtype_,
                                            static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "TensorListGetItem run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_TensorListGetItem, DSPKernelCreator<TensorListGetItemDSPKernel>)
#endif
}  // namespace mindspore::kernel
