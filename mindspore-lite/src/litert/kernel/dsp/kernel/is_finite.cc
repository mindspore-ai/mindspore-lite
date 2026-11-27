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

#include "src/litert/kernel/dsp/kernel/is_finite.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_IsFinite;

namespace mindspore::kernel {

constexpr int kInIdx = 0;
constexpr int kOutIdx = 0;

static bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16 || dtype == kNumberTypeComplex64) {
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

int IsFiniteDSPKernel::CheckSpecs() {
  // infer forces bool output; SDK selects the fp/hp/i16/... kernel from the input dtype.
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "is_finite expects one input and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "is_finite input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type())) {
    MS_LOG(ERROR) << "is_finite unsupported input dtype: " << static_cast<int>(input->data_type());
    return RET_ERROR;
  }
  if (output->data_type() != kNumberTypeBool) {
    MS_LOG(ERROR) << "is_finite output must be bool (infer forces it).";
    return RET_ERROR;
  }
  const auto elems = input->ElementsNum();
  if (elems <= 0 || output->ElementsNum() != elems) {
    MS_LOG(ERROR) << "is_finite element num mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int IsFiniteDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx]->data() == nullptr || out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "IsFiniteDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int IsFiniteDSPKernel::Prepare() { return RET_OK; }

int IsFiniteDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "IsFiniteDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "IsFiniteDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "IsFiniteDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const auto elems = input->ElementsNum();
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = is_finite_func(in_ptr, out_ptr, length, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_IsFinite, DSPKernelCreator<IsFiniteDSPKernel>)
#endif
}  // namespace mindspore::kernel
