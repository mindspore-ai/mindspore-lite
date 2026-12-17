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

#include "src/litert/kernel/dsp/kernel/tensor_list_reserve.h"
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"
#include "src/tensorlist.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_TensorListReserve;

namespace mindspore::kernel {
namespace {
constexpr size_t kShapeIdx = 0;
constexpr size_t kNumElementsIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kShapeRank = 1;
constexpr int64_t kNumElementsCount = 1;
constexpr int kListShapeRank = 1;
// Layout of the shared scratch: [element shape size][element shape dims...][list shape size][list shape value].
constexpr size_t kShapeSizeSlot = 0;
constexpr size_t kShapeDimsStart = 1;
constexpr size_t kTailSlots = 2;

bool IsShapeDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }

bool IsSupportedElementDtype(TypeId dtype) {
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

int TensorListReserveDSPKernel::CheckSpecs() { return CheckContract(false); }

int TensorListReserveDSPKernel::CheckContract(bool require_data) const {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckParameter() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckOperands(require_data) != RET_OK) {
    return RET_ERROR;
  }
  const auto *num_elements = in_tensors_[kNumElementsIdx];
  if (num_elements->data() == nullptr) {
    return RET_OK;
  }
  const int count = *reinterpret_cast<const int32_t *>(num_elements->data());
  const auto output_shape = out_tensors_[kOutputIdx]->shape();
  if (count < 0) {
    MS_LOG(ERROR) << "TensorListReserve num_elements is " << count << ".";
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve DSP runtime is null.";
    return RET_ERROR;
  }
  // num_elements is external data and drives the host per-element shape vector and list tensors in
  // ApplyOutput; bound it so a bad value is refused instead of aborting on allocation failure (exceptions
  // are disabled). One list entry ultimately costs at least a TensorC plus its object, well above one int.
  const uint64_t max_count = dsp_runtime_->GetMaxAllocSize() / sizeof(int32_t);
  if (static_cast<uint64_t>(count) > max_count) {
    MS_LOG(ERROR) << "TensorListReserve num_elements " << count << " exceeds limit " << max_count << ".";
    return RET_ERROR;
  }
  // Only the create-time shape comes from the model; after a run this output carries the shape the kernel
  // wrote itself, so the comparison is not repeated at run time (a later run may reserve a different count).
  if (!require_data && output_shape.size() == 1 && output_shape[0] != -1 && output_shape[0] != count) {
    MS_LOG(ERROR) << "TensorListReserve output list shape holds " << output_shape[0] << " against " << count
                  << " reserved elements.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListReserveDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "TensorListReserve expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TensorListReserve expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kShapeIdx] == nullptr || in_tensors_[kNumElementsIdx] == nullptr ||
      out_tensors_[kOutputIdx] == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve tensor is null.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != kObjectTypeTensorType) {
    MS_LOG(ERROR) << "TensorListReserve output must be a TensorList.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListReserveDSPKernel::CheckParameter() const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve parameter is null.";
    return RET_ERROR;
  }
  if (!IsSupportedElementDtype(static_cast<TypeId>(param_->element_dtype_))) {
    MS_LOG(ERROR) << "TensorListReserve element dtype " << param_->element_dtype_ << " has no DSP kernel.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListReserveDSPKernel::CheckOperands(bool require_data) const {
  const auto *shape = in_tensors_[kShapeIdx];
  if (!IsShapeDtype(shape->data_type()) || shape->shape().size() != kShapeRank) {
    MS_LOG(ERROR) << "TensorListReserve element shape must be a one-dimensional int32 tensor.";
    return RET_ERROR;
  }
  const int64_t shape_size = shape->ElementsNum();
  if (shape_size <= 0 || shape_size > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "TensorListReserve element shape holds " << shape_size << " dims, outside the accepted range.";
    return RET_ERROR;
  }
  const auto *num_elements = in_tensors_[kNumElementsIdx];
  if (!IsShapeDtype(num_elements->data_type()) || num_elements->ElementsNum() != kNumElementsCount) {
    MS_LOG(ERROR) << "TensorListReserve num_elements must be a single int32 value.";
    return RET_ERROR;
  }
  if (require_data && (shape->data() == nullptr || num_elements->data() == nullptr)) {
    MS_LOG(ERROR) << "TensorListReserve input data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListReserveDSPKernel::ReadNumElements(int *num_elements) const {
  const auto *tensor = in_tensors_[kNumElementsIdx];
  if (tensor->data() == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve num_elements data is null.";
    return RET_ERROR;
  }
  const auto value = *reinterpret_cast<const int32_t *>(tensor->data());
  if (value < 0) {
    MS_LOG(ERROR) << "TensorListReserve num_elements is " << value << ".";
    return RET_ERROR;
  }
  *num_elements = value;
  return RET_OK;
}

int TensorListReserveDSPKernel::StageShape(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                           uint64_t *device_ptr, void **uploaded) const {
  const auto *shape = in_tensors_[kShapeIdx];
  const uint64_t fetched = allocator->GetDeviceMemPtr(shape->data());
  if (fetched != 0) {
    *device_ptr = fetched;
    return RET_OK;
  }
  const size_t bytes = static_cast<size_t>(shape->ElementsNum()) * sizeof(int);
  void *buffer = allocator->Malloc(bytes);
  if (buffer == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve failed to stage the element shape.";
    return RET_ERROR;
  }
  std::memcpy(buffer, shape->data(), bytes);
  *device_ptr = allocator->GetDeviceMemPtr(buffer);
  if (*device_ptr == 0) {
    allocator->Free(buffer);
    MS_LOG(ERROR) << "TensorListReserve staged element shape has no device ptr.";
    return RET_ERROR;
  }
  *uploaded = buffer;
  return RET_OK;
}

int TensorListReserveDSPKernel::CheckMetadata(const int *scratch, size_t shape_size, int num_elements) const {
  const int device_shape_size = scratch[kShapeSizeSlot];
  const int device_list_size = scratch[kShapeDimsStart + shape_size];
  const int device_list_shape = scratch[kShapeDimsStart + shape_size + 1];
  if (device_shape_size != static_cast<int>(shape_size) || device_list_size != kListShapeRank ||
      device_list_shape != num_elements) {
    MS_LOG(ERROR) << "TensorListReserve device metadata does not match: shape_size=" << device_shape_size
                  << ", list_size=" << device_list_size << ", list_shape=" << device_list_shape;
    return RET_ERROR;
  }
  const auto *shape_data = reinterpret_cast<const int *>(in_tensors_[kShapeIdx]->data());
  for (size_t i = 0; i < shape_size; ++i) {
    if (scratch[kShapeDimsStart + i] != shape_data[i]) {
      MS_LOG(ERROR) << "TensorListReserve device element shape differs at dim " << i;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorListReserveDSPKernel::InvokeDevice(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, void *scratch,
                                             uint64_t shape_device_ptr, size_t shape_size, int num_elements) {
  const uint64_t scratch_device_ptr = allocator->GetDeviceMemPtr(scratch);
  if (scratch_device_ptr == 0) {
    MS_LOG(ERROR) << "TensorListReserve scratch has no device ptr.";
    return RET_ERROR;
  }
  const uint64_t shape_size_ptr = scratch_device_ptr + kShapeSizeSlot * sizeof(int);
  const uint64_t shape_dims_ptr = scratch_device_ptr + kShapeDimsStart * sizeof(int);
  const uint64_t list_size_ptr = scratch_device_ptr + (kShapeDimsStart + shape_size) * sizeof(int);
  const uint64_t list_shape_ptr = list_size_ptr + sizeof(int);
  const int ret =
    tensorlist_reserve_func(shape_device_ptr, shape_size_ptr, shape_dims_ptr, list_size_ptr, list_shape_ptr,
                            num_elements, static_cast<int>(shape_size), static_cast<unsigned int>(core_mask_),
                            param_->element_dtype_, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "TensorListReserve run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

int TensorListReserveDSPKernel::ReadMetadata(const int *scratch, size_t shape_size, int num_elements, int *shape_value,
                                             std::vector<int> *element_shape) const {
  if (CheckMetadata(scratch, shape_size, num_elements) != RET_OK) {
    return RET_ERROR;
  }
  *shape_value = scratch[kShapeDimsStart + shape_size + 1];
  element_shape->assign(scratch + kShapeDimsStart, scratch + kShapeDimsStart + shape_size);
  return RET_OK;
}

int TensorListReserveDSPKernel::RunOnDevice(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                            int num_elements) {
  const size_t shape_size = static_cast<size_t>(in_tensors_[kShapeIdx]->ElementsNum());
  const size_t slot_count = kShapeDimsStart + shape_size + kTailSlots;
  auto *scratch = static_cast<int *>(allocator->Malloc(slot_count * sizeof(int)));
  if (scratch == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve failed to allocate device scratch.";
    return RET_ERROR;
  }
  uint64_t shape_device_ptr = 0;
  void *uploaded = nullptr;
  int status = StageShape(allocator, &shape_device_ptr, &uploaded);
  if (status == RET_OK) {
    status = InvokeDevice(allocator, scratch, shape_device_ptr, shape_size, num_elements);
  }
  int shape_value = 0;
  std::vector<int> element_shape;
  if (status == RET_OK) {
    status = ReadMetadata(scratch, shape_size, num_elements, &shape_value, &element_shape);
  }
  allocator->Free(scratch);
  allocator->Free(uploaded);
  if (status != RET_OK) {
    return RET_ERROR;
  }
  return ApplyOutput(shape_value, element_shape);
}

int TensorListReserveDSPKernel::Run() {
  if (CheckContract(true) != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve allocator is null.";
    return RET_ERROR;
  }
  int num_elements = 0;
  if (ReadNumElements(&num_elements) != RET_OK) {
    return RET_ERROR;
  }
  return RunOnDevice(allocator, num_elements);
}

int TensorListReserveDSPKernel::ApplyOutput(int shape_value, const std::vector<int> &element_shape) const {
  auto *output = reinterpret_cast<lite::TensorList *>(out_tensors_[kOutputIdx]);
  if (output == nullptr) {
    MS_LOG(ERROR) << "TensorListReserve output is null.";
    return RET_ERROR;
  }
  output->set_element_shape(element_shape);
  output->set_shape(std::vector<int>{shape_value});
  if (static_cast<int>(output->tensors().size()) < shape_value) {
    const std::vector<std::vector<int>> tensor_shapes(static_cast<size_t>(shape_value), std::vector<int>());
    if (output->MallocTensorListData(kTypeUnknown, tensor_shapes) != RET_OK) {
      MS_LOG(ERROR) << "TensorListReserve failed to allocate the list tensors.";
      return RET_ERROR;
    }
  }
  output->set_tensors_data_type(static_cast<TypeId>(param_->element_dtype_));
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TensorListReserve, DSPKernelCreator<TensorListReserveDSPKernel>)
}  // namespace mindspore::kernel
