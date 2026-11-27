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

#include "src/litert/kernel/dsp/kernel/logical_not.h"
#include <climits>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LogicalNot;

namespace mindspore::kernel {

constexpr int kInIdx = 0;
constexpr int kOutIdx = 0;

// logical_not_func is keyed by the INPUT dtype, and the verdict comes back in that same width: the
// dsplib references return the type they were handed, so an integer operand is negated into an integer
// 0 or 1 rather than being widened. The output therefore has to keep the dtype of the input.
static TypeId ExpectedOutDtype(TypeId in_dtype) { return in_dtype; }

static bool IsSupportedLogicalNotDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}

int LogicalNotDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "logical_not kernel input size invalid: in=" << in_tensors_.size();
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "logical_not kernel output size invalid: out=" << out_tensors_.size();
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  if (!IsSupportedLogicalNotDtype(input->data_type())) {
    MS_LOG(ERROR) << "logical_not unsupported input dtype: " << static_cast<int>(input->data_type());
    return RET_ERROR;
  }
  if (output->data_type() != ExpectedOutDtype(input->data_type())) {
    MS_LOG(ERROR) << "logical_not output dtype mismatch: in=" << static_cast<int>(input->data_type())
                  << " out=" << static_cast<int>(output->data_type());
    return RET_ERROR;
  }
  const auto elems = output->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "logical_not invalid length: " << elems;
    return RET_ERROR;
  }
  return RET_OK;
}

int LogicalNotDSPKernel::Prepare() { return RET_OK; }

int LogicalNotDSPKernel::Run() {
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "LogicalNotDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "LogicalNotDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "LogicalNotDSPKernel device ptr is null.";
    return RET_ERROR;
  }

  const auto elems = output->ElementsNum();
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = logical_not_func(in_ptr, out_ptr, static_cast<uint64_t>(elems), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "LogicalNotDSPKernel run failed, dtype=" << dtype;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LogicalNot, DSPKernelCreator<LogicalNotDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_LogicalNot, DSPKernelCreator<LogicalNotDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_LogicalNot, DSPKernelCreator<LogicalNotDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LogicalNot, DSPKernelCreator<LogicalNotDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 and fp64. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_LogicalNot, DSPKernelCreator<LogicalNotDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_LogicalNot, DSPKernelCreator<LogicalNotDSPKernel>)
#endif
}  // namespace mindspore::kernel
