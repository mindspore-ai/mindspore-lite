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

#include "src/litert/kernel/dsp/kernel/cum_sum.h"
#include <climits>
#include <cstdint>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_CumSum;

namespace mindspore::kernel {

constexpr int kDataIdx = 0;
constexpr int kAxisIdx = 1;
constexpr int kOutIdx = 0;
constexpr int kMaxDim = 8;

static bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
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

static int ResolveAxis(const lite::Tensor *axis_tensor, int rank) {
  const auto *axis_data = reinterpret_cast<const int *>(axis_tensor->data());
  if (axis_data == nullptr) {
    return -1;
  }
  int axis = axis_data[0];
  if (axis < 0) {
    axis += rank;
  }
  return axis;
}

static bool ResolveDims(const std::vector<int> &shape, int axis, int *out_dim, int *axis_dim, int *inner_dim) {
  int64_t out = 1;
  int64_t inner = 1;
  for (int i = 0; i < axis; ++i) {
    if (shape[i] <= 0 || out > INT32_MAX / shape[i]) {
      return false;
    }
    out *= shape[i];
  }
  for (int i = axis + 1; i < static_cast<int>(shape.size()); ++i) {
    if (shape[i] <= 0 || inner > INT32_MAX / shape[i]) {
      return false;
    }
    inner *= shape[i];
  }
  if (shape[axis] <= 0) {
    return false;
  }
  *out_dim = static_cast<int>(out);
  *axis_dim = shape[axis];
  *inner_dim = static_cast<int>(inner);
  return true;
}

int CumSumDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "cum_sum expects two inputs and one output.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "cum_sum param is null.";
    return RET_ERROR;
  }
  // The DSP cum_sum kernel has no reverse variant; reverse must fall back to CPU.
  if (param_->reverse_) {
    MS_LOG(ERROR) << "cum_sum reverse is not supported on DSP.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *axis_tensor = in_tensors_[kAxisIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || axis_tensor == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "cum_sum input/axis/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type()) || input->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "cum_sum unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  if (axis_tensor->data_type() != kNumberTypeInt32 || axis_tensor->ElementsNum() != 1) {
    MS_LOG(ERROR) << "cum_sum axis must be an int32 scalar.";
    return RET_ERROR;
  }
  return RET_OK;
}

int CumSumDSPKernel::CheckRunPreconditions(int *axis) {
  if (param_ == nullptr || in_tensors_.size() != INPUT_TENSOR_SIZE_2 || in_tensors_[kDataIdx] == nullptr ||
      in_tensors_[kAxisIdx] == nullptr) {
    MS_LOG(ERROR) << "CumSumDSPKernel param/input invalid.";
    return RET_ERROR;
  }
  // These are also checked in CheckSpecs, but that may be skipped for dynamic shape; guard them at run time too.
  if (param_->reverse_) {
    MS_LOG(ERROR) << "CumSumDSPKernel reverse is not supported on DSP.";
    return RET_ERROR;
  }
  const auto *axis_tensor = in_tensors_[kAxisIdx];
  if (axis_tensor->data_type() != kNumberTypeInt32 || axis_tensor->ElementsNum() != 1) {
    MS_LOG(ERROR) << "CumSumDSPKernel axis must be an int32 scalar.";
    return RET_ERROR;
  }
  const auto &shape = in_tensors_[kDataIdx]->shape();
  const int rank = static_cast<int>(shape.size());
  if (rank <= 0 || rank > kMaxDim) {
    MS_LOG(ERROR) << "CumSumDSPKernel input rank invalid.";
    return RET_ERROR;
  }
  *axis = ResolveAxis(in_tensors_[kAxisIdx], rank);
  if (*axis < 0 || *axis >= rank || shape[*axis] <= 0) {
    MS_LOG(ERROR) << "CumSumDSPKernel invalid axis.";
    return RET_ERROR;
  }
  for (const auto *output : out_tensors_) {
    if (output == nullptr || output->data() == nullptr) {
      MS_LOG(ERROR) << "CumSumDSPKernel output tensor/data is null.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int CumSumDSPKernel::Prepare() { return RET_OK; }

int CumSumDSPKernel::Run() {
  int axis = 0;
  if (CheckRunPreconditions(&axis) != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *output = out_tensors_[kOutIdx];
  int out_dim = 0;
  int axis_dim = 0;
  int inner_dim = 0;
  if (!ResolveDims(input->shape(), axis, &out_dim, &axis_dim, &inner_dim)) {
    MS_LOG(ERROR) << "CumSumDSPKernel invalid dims.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr || input->data() == nullptr) {
    MS_LOG(ERROR) << "CumSumDSPKernel allocator/input invalid.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "CumSumDSPKernel device ptr is null.";
    return RET_ERROR;
  }

  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int exclusive = param_->exclusive_ ? 1 : 0;
  int ret = cum_sum_func(in_ptr, out_ptr, out_dim, axis_dim, inner_dim, exclusive, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 and complex64.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and complex128. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_CumSum, DSPKernelCreator<CumSumDSPKernel>)
#endif
}  // namespace mindspore::kernel
