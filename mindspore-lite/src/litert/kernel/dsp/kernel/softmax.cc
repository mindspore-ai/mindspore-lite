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

#include "src/litert/kernel/dsp/kernel/softmax.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "src/common/utils.h"
#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/softmax_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Softmax;

namespace mindspore::kernel {
namespace {
constexpr size_t kMinRank = 1;
constexpr size_t kMaxRank = 8;

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8) {
    return true;
  }
#endif
  return false;
}
}  // namespace

SoftmaxDSPKernel::~SoftmaxDSPKernel() {
  if (allocator_ != nullptr && sum_buffer_ != nullptr) {
    allocator_->Free(sum_buffer_);
    sum_buffer_ = nullptr;
  }
  sum_bytes_ = 0;
  allocator_ = nullptr;
}

int SoftmaxDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return CheckSpecs();
}

int SoftmaxDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Softmax parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Softmax expects " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Softmax expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *input = in_tensors_[0];
  const lite::Tensor *output = out_tensors_[0];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "Softmax input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "Softmax unsupported dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != data_type) {
    MS_LOG(ERROR) << "Softmax output dtype " << static_cast<int>(output->data_type()) << " against the input dtype "
                  << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (output->shape() != input->shape()) {
    MS_LOG(ERROR) << "Softmax output is not the shape of its input: normalisation keeps the shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

// Mirrors InitSoftmaxParam in the nnacl softmax kernel: -1 counts from the last axis, and the outer planes are
// the axes before the normalised one while the inner size is the product of the axes after it.
int SoftmaxDSPKernel::ResolveAxes() {
  const auto &shape = in_tensors_[0]->shape();
  if (shape.size() < kMinRank || shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "Softmax input has rank " << shape.size() << "; the device reads between " << kMinRank << " and "
                  << kMaxRank << " axes.";
    return RET_ERROR;
  }
  const auto rank = static_cast<int>(shape.size());
  const auto bad_extent = std::find_if(shape.begin(), shape.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != shape.end()) {
    MS_LOG(ERROR) << "Softmax input holds an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SoftmaxParameter *>(op_parameter_);
  int axis = param->axis_;
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    MS_LOG(ERROR) << "Softmax names axis " << param->axis_ << " of an input with " << rank << " axes.";
    return RET_ERROR;
  }
  // The device counts the plane sizes in an int, so the products are formed in int64 and bounded explicitly.
  int64_t outer_size = 1;
  for (int i = 0; i < axis; ++i) {
    outer_size *= shape[static_cast<size_t>(i)];
    if (outer_size > std::numeric_limits<int32_t>::max()) {
      MS_LOG(ERROR) << "Softmax outer planes exceed the int range the device counts in.";
      return RET_ERROR;
    }
  }
  int64_t inner_size = 1;
  for (int i = axis + 1; i < rank; ++i) {
    inner_size *= shape[static_cast<size_t>(i)];
    if (inner_size > std::numeric_limits<int32_t>::max()) {
      MS_LOG(ERROR) << "Softmax inner planes exceed the int range the device counts in.";
      return RET_ERROR;
    }
  }
  if (outer_size * inner_size > std::numeric_limits<int32_t>::max()) {
    MS_LOG(ERROR) << "Softmax sum buffer would hold " << outer_size * inner_size << " elements.";
    return RET_ERROR;
  }
  axis_ = axis;
  axis_size_ = shape[static_cast<size_t>(axis)];
  inner_size_ = inner_size;
  outer_size_ = outer_size;
  return RET_OK;
}

int SoftmaxDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  if (ResolveAxes() != RET_OK) {
    return RET_ERROR;
  }
  const auto elements = in_tensors_[0]->ElementsNum();
  if (elements <= 0 || elements > std::numeric_limits<int>::max()) {
    MS_LOG(ERROR) << "Softmax holds " << elements << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SoftmaxDSPKernel::CheckScratch(size_t bytes) {
  // A resized graph may skip Prepare, so the allocator is taken and checked at the point of use.
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Softmax DSP allocator is null.";
    return RET_ERROR;
  }
  if (sum_buffer_ != nullptr && sum_bytes_ >= bytes) {
    return RET_OK;
  }
  if (sum_buffer_ != nullptr) {
    allocator_->Free(sum_buffer_);
    sum_buffer_ = nullptr;
    sum_bytes_ = 0;
  }
  sum_buffer_ = allocator_->Malloc(bytes);
  if (sum_buffer_ == nullptr) {
    MS_LOG(ERROR) << "Softmax sum buffer of " << bytes << " bytes was not allocated.";
    return RET_ERROR;
  }
  sum_bytes_ = bytes;
  return RET_OK;
}

int SoftmaxDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[0];
  auto *output = out_tensors_[0];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "Softmax input or output data is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  // One sum per element of the outer planes, as in the nnacl kernel.
  const size_t sum_elements = static_cast<size_t>(outer_size_) * static_cast<size_t>(inner_size_);
  if (CheckScratch(sum_elements * lite::DataTypeSize(data_type)) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator_->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator_->GetDeviceMemPtr(output->data());
  const uint64_t sum_ptr = allocator_->GetDeviceMemPtr(sum_buffer_);
  if (input_ptr == 0 || output_ptr == 0 || sum_ptr == 0) {
    MS_LOG(ERROR) << "Softmax device memory pointer is null.";
    return RET_ERROR;
  }
  const int ret =
    softmax_func(input_ptr, output_ptr, sum_ptr, axis_, static_cast<int>(input->shape().size()),
                 static_cast<int>(inner_size_), static_cast<int>(outer_size_), static_cast<int>(axis_size_),
                 static_cast<unsigned int>(core_mask_), static_cast<int>(data_type), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Softmax, DSPKernelCreator<SoftmaxDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Softmax, DSPKernelCreator<SoftmaxDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Softmax, DSPKernelCreator<SoftmaxDSPKernel>)
#endif
}  // namespace mindspore::kernel
