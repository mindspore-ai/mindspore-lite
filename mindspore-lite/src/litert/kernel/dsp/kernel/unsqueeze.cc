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

#include "src/litert/kernel/dsp/kernel/unsqueeze.h"
#include <cstdint>
#include "src/litert/kernel_registry.h"
#include "nnacl_c/unsqueeze_parameter.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Unsqueeze;

namespace mindspore::kernel {

constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr int64_t kMinElements = 1;

static bool IsSupportedDtype(TypeId dtype) {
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

// dims_ may hold axes in [0, out_rank) or negative axes counted from the tail of the output shape (infer accepts
// dim + out_rank). Reject out-of-range axes here so the scheduler falls back for malformed parameters.
static int ResolveAxis(int axis, int output_rank) { return axis >= 0 ? axis : output_rank + axis; }

static bool AreAxesValid(const UnSqueezeParameter *param, int output_rank) {
  if (param == nullptr || output_rank <= 0) {
    return false;
  }
  if (param->num_dim_ < 0 || param->num_dim_ > COMM_SHAPE_SIZE) {
    return false;
  }
  int previous = -1;
  for (int i = 0; i < param->num_dim_; ++i) {
    const int axis = ResolveAxis(param->dims_[i], output_rank);
    if (axis < 0 || axis >= output_rank || axis <= previous) {
      return false;
    }
    previous = axis;
  }
  return true;
}

int UnsqueezeDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "unsqueeze expects one input and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "unsqueeze input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type())) {
    MS_LOG(ERROR) << "unsqueeze unsupported input dtype: " << static_cast<int>(input->data_type());
    return RET_ERROR;
  }
  if (output->data_type() != input->data_type()) {
    MS_LOG(ERROR) << "unsqueeze output dtype must match input dtype.";
    return RET_ERROR;
  }
  const int64_t in_elements = input->ElementsNum();
  if (in_elements < kMinElements || output->ElementsNum() != in_elements) {
    MS_LOG(ERROR) << "unsqueeze element num invalid or inconsistent.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const UnSqueezeParameter *>(op_parameter_);
  if (!AreAxesValid(param, static_cast<int>(output->shape().size()))) {
    MS_LOG(ERROR) << "unsqueeze axes are invalid for the output rank.";
    return RET_ERROR;
  }
  return RET_OK;
}

int UnsqueezeDSPKernel::CheckRunPreconditions() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1 ||
      in_tensors_[kInputIdx] == nullptr || out_tensors_[kOutputIdx] == nullptr) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel input/output tensor is invalid.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (!IsSupportedDtype(input->data_type()) || output->data_type() != input->data_type()) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel dtype mismatch or unsupported dtype.";
    return RET_ERROR;
  }
  if (input->ElementsNum() < kMinElements || output->ElementsNum() != input->ElementsNum()) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel element num invalid or inconsistent.";
    return RET_ERROR;
  }
  return RET_OK;
}

int UnsqueezeDSPKernel::Prepare() { return RET_OK; }

int UnsqueezeDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "UnsqueezeDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(output->ElementsNum());
  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = unsqueeze_func(in_ptr, out_ptr, length, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Unsqueeze, DSPKernelCreator<UnsqueezeDSPKernel>)
#endif
}  // namespace mindspore::kernel
