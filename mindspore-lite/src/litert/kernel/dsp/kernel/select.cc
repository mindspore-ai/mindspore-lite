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

#include "src/litert/kernel/dsp/kernel/select.h"
#include <algorithm>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Select;

namespace mindspore::kernel {

namespace {
constexpr size_t kConditionIdx = 0;
constexpr size_t kInput0Idx = 1;
constexpr size_t kInput1Idx = 2;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputCount = 3;
constexpr size_t kOutputCount = 1;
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

bool IsValidDims(const std::vector<int> &shape) {
  return !shape.empty() && shape.size() <= kMaxRank &&
         std::all_of(shape.begin(), shape.end(), [](int d) { return d > 0; });
}
}  // namespace

int SelectDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != kInputCount || out_tensors_.size() != kOutputCount) {
    MS_LOG(ERROR) << "select expects 3 inputs and 1 output.";
    return RET_ERROR;
  }
  const auto *condition = in_tensors_[kConditionIdx];
  const auto *input0 = in_tensors_[kInput0Idx];
  const auto *input1 = in_tensors_[kInput1Idx];
  const auto *output = out_tensors_[kOutputIdx];
  if (condition == nullptr || input0 == nullptr || input1 == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "select input/output tensor is null.";
    return RET_ERROR;
  }
  if (condition->data_type() != kNumberTypeBool) {
    MS_LOG(ERROR) << "select condition must be bool.";
    return RET_ERROR;
  }
  const auto dtype = input0->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "select unsupported input dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  if (input1->data_type() != dtype || output->data_type() != dtype) {
    MS_LOG(ERROR) << "select input0/input1/output dtype mismatch.";
    return RET_ERROR;
  }
  if (!IsValidDims(condition->shape()) || !IsValidDims(input0->shape()) || !IsValidDims(input1->shape()) ||
      !IsValidDims(output->shape())) {
    MS_LOG(ERROR) << "select input/output shapes must be 1.." << kMaxRank << " positive dims.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SelectDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  for (const auto *tensor : in_tensors_) {
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "SelectDSPKernel input tensor/data invalid.";
      return RET_ERROR;
    }
  }
  if (out_tensors_[kOutputIdx] == nullptr || out_tensors_[kOutputIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "SelectDSPKernel output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SelectDSPKernel::Prepare() { return RET_OK; }

int SelectDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SelectDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t in0_ptr = allocator->GetDeviceMemPtr(in_tensors_[kInput0Idx]->data());
  const uint64_t in1_ptr = allocator->GetDeviceMemPtr(in_tensors_[kInput1Idx]->data());
  const uint64_t cond_ptr = allocator->GetDeviceMemPtr(in_tensors_[kConditionIdx]->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(out_tensors_[kOutputIdx]->data());
  if (in0_ptr == 0 || in1_ptr == 0 || cond_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "SelectDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const auto &in0_shape = in_tensors_[kInput0Idx]->shape();
  const auto &in1_shape = in_tensors_[kInput1Idx]->shape();
  const auto &cond_shape = in_tensors_[kConditionIdx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  std::vector<int> in0_dims(in0_shape.begin(), in0_shape.end());
  std::vector<int> in1_dims(in1_shape.begin(), in1_shape.end());
  std::vector<int> cond_dims(cond_shape.begin(), cond_shape.end());
  std::vector<int> out_dims(out_shape.begin(), out_shape.end());
  const int dtype = static_cast<int>(in_tensors_[kInput0Idx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = select_func(in0_ptr, in1_ptr, cond_ptr, out_ptr, in0_dims.data(), static_cast<int>(in0_dims.size()),
                        in1_dims.data(), static_cast<int>(in1_dims.size()), cond_dims.data(),
                        static_cast<int>(cond_dims.size()), out_dims.data(), static_cast<int>(out_dims.size()),
                        core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

// Select takes a bool condition as in[0]; the scheduler selects by that input dtype.
// The SDK data dtype is resolved from in[1] inside Run().
REG_KERNEL(kDSP, kNumberTypeBool, PrimitiveType_Select, DSPKernelCreator<SelectDSPKernel>)
}  // namespace mindspore::kernel
