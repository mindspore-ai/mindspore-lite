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

#include "src/litert/kernel/dsp/kernel/size.h"
#include <algorithm>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Size;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
constexpr size_t kOutputElems = 1;
constexpr size_t kMaxRank = 8;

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

int SizeDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "size expects one input and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "size input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type())) {
    MS_LOG(ERROR) << "size unsupported input dtype: " << static_cast<int>(input->data_type());
    return RET_ERROR;
  }
  if (output->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "size output must be int32 (infer forces it).";
    return RET_ERROR;
  }
  const auto &shape = input->shape();
  if (shape.empty() || shape.size() > kMaxRank ||
      std::any_of(shape.begin(), shape.end(), [](int d) { return d <= 0; })) {
    MS_LOG(ERROR) << "size input shape must be 1.." << kMaxRank << " positive dims.";
    return RET_ERROR;
  }
  if (output->ElementsNum() != static_cast<int64_t>(kOutputElems)) {
    MS_LOG(ERROR) << "size output must hold exactly one element.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SizeDSPKernel::CheckRunPreconditions() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1 ||
      in_tensors_[kInIdx] == nullptr || out_tensors_[kOutIdx] == nullptr) {
    MS_LOG(ERROR) << "SizeDSPKernel input/output tensor invalid.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "SizeDSPKernel output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SizeDSPKernel::Prepare() { return RET_OK; }

int SizeDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SizeDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutIdx];
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_ptr == 0) {
    MS_LOG(ERROR) << "SizeDSPKernel output device ptr is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto &shape = input->shape();
  if (shape.empty() || shape.size() > kMaxRank ||
      std::any_of(shape.begin(), shape.end(), [](int d) { return d <= 0; })) {
    MS_LOG(ERROR) << "SizeDSPKernel input shape is invalid at run time.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = size_func(out_ptr, shape.data(), static_cast<int>(shape.size()), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Size, DSPKernelCreator<SizeDSPKernel>)
#endif
}  // namespace mindspore::kernel
