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

#include "src/litert/kernel/dsp/kernel/all_gather.h"
#include <climits>
#include <string>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_AllGather;

namespace mindspore::kernel {

constexpr int kInIdx = 0;
constexpr int kOutIdx = 0;
constexpr int kFirstDim = 0;

static bool IsSupportedAllGatherDtype(TypeId dtype) {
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

int AllGatherDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "all_gather kernel input size invalid: in=" << in_tensors_.size();
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "all_gather kernel output size invalid: out=" << out_tensors_.size();
    return RET_ERROR;
  }
  if (param_ == nullptr || param_->rank_size_ <= 0) {
    MS_LOG(ERROR) << "all_gather rank_size invalid.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  if (!IsSupportedAllGatherDtype(output->data_type())) {
    MS_LOG(ERROR) << "all_gather unsupported dtype: " << static_cast<int>(output->data_type());
    return RET_ERROR;
  }
  if (input->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "all_gather input dtype mismatch with output.";
    return RET_ERROR;
  }
  const auto &in_shape = input->shape();
  if (in_shape.empty() || in_shape[kFirstDim] <= 0) {
    MS_LOG(ERROR) << "all_gather input first dim must be positive.";
    return RET_ERROR;
  }
  const auto in_elems = input->ElementsNum();
  const auto out_elems = output->ElementsNum();
  if (in_elems <= 0 || out_elems != in_elems * param_->rank_size_) {
    MS_LOG(ERROR) << "all_gather element num invalid: in=" << in_elems << " out=" << out_elems
                  << " rank=" << param_->rank_size_;
    return RET_ERROR;
  }
  return RET_OK;
}

int AllGatherDSPKernel::Prepare() { return RET_OK; }

int AllGatherDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs when the output shape still contains -1.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "AllGatherDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "AllGatherDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "AllGatherDSPKernel device ptr is null.";
    return RET_ERROR;
  }

  const int input_rank = static_cast<int>(input->shape()[kFirstDim]);
  const auto elems_per_shard = input->ElementsNum() / input_rank;
  if (elems_per_shard <= 0 || elems_per_shard > INT_MAX) {
    MS_LOG(ERROR) << "AllGatherDSPKernel invalid data size: " << elems_per_shard;
    return RET_ERROR;
  }
  const int data_size = static_cast<int>(elems_per_shard);
  const int output_rank = param_->rank_size_;

  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = all_gather_func(in_ptr, out_ptr, input_rank, output_rank, data_size, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and complex128. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_AllGather, DSPKernelCreator<AllGatherDSPKernel>)
#endif
}  // namespace mindspore::kernel
