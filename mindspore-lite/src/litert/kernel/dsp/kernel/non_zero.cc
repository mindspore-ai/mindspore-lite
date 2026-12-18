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

#include "src/litert/kernel/dsp/kernel/non_zero.h"
#include <algorithm>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_NonZero;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
constexpr size_t kMinRank = 1;
constexpr size_t kMaxRank = 8;
constexpr size_t kOutputRank = 2;
constexpr size_t kNumSlots = 8;
constexpr size_t kInt32Size = sizeof(int32_t);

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

NonZeroDSPKernel::~NonZeroDSPKernel() {
  if (allocator_ != nullptr && num_buffer_ != nullptr) {
    allocator_->Free(num_buffer_);
  }
  num_buffer_ = nullptr;
}

int NonZeroDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "non_zero expects one input and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "non_zero input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type())) {
    MS_LOG(ERROR) << "non_zero unsupported input dtype: " << static_cast<int>(input->data_type());
    return RET_ERROR;
  }
  if (output->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "non_zero output must be int32.";
    return RET_ERROR;
  }
  const auto &shape = input->shape();
  if (shape.size() < kMinRank || shape.size() > kMaxRank ||
      std::any_of(shape.begin(), shape.end(), [](int d) { return d <= 0; })) {
    MS_LOG(ERROR) << "non_zero input shape rank must be 1.." << kMaxRank << " with positive dims.";
    return RET_ERROR;
  }
  if (output->shape().size() != kOutputRank || output->shape()[1] != static_cast<int>(shape.size())) {
    MS_LOG(ERROR) << "non_zero output must be 2D with second dim equal to input rank.";
    return RET_ERROR;
  }
  int64_t input_elements = 1;
  for (int dim : shape) {
    if (input_elements > INT32_MAX / dim) {
      MS_LOG(ERROR) << "non_zero input element count overflows.";
      return RET_ERROR;
    }
    input_elements *= dim;
  }
  if (output->shape()[0] < input_elements) {
    MS_LOG(ERROR) << "non_zero output capacity is smaller than the worst-case nonzero count.";
    return RET_ERROR;
  }
  return RET_OK;
}

int NonZeroDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx]->data() == nullptr || out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "NonZeroDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int NonZeroDSPKernel::InitNumBuffer() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "NonZeroDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (num_buffer_ == nullptr) {
    num_buffer_ = allocator_->Malloc(kNumSlots * kInt32Size);
    if (num_buffer_ == nullptr) {
      MS_LOG(ERROR) << "NonZeroDSPKernel allocate num buffer failed.";
      return RET_ERROR;
    }
    num_device_ptr_ = allocator_->GetDeviceMemPtr(num_buffer_);
    if (num_device_ptr_ == 0) {
      MS_LOG(ERROR) << "NonZeroDSPKernel num buffer device ptr is null.";
      allocator_->Free(num_buffer_);
      num_buffer_ = nullptr;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int NonZeroDSPKernel::Prepare() { return RET_OK; }

int NonZeroDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  if (InitNumBuffer() != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  const uint64_t in_ptr = allocator_->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator_->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "NonZeroDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const auto &shape = input->shape();
  const std::vector<int> shape_data(shape.begin(), shape.end());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = non_zero_func(in_ptr, out_ptr, num_device_ptr_, shape_data.data(), static_cast<int>(shape_data.size()),
                          core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_NonZero, DSPKernelCreator<NonZeroDSPKernel>)
#endif
}  // namespace mindspore::kernel
