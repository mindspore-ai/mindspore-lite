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

#include "src/litert/kernel/dsp/kernel/invert_permutation.h"
#include <climits>
#include <cstdint>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_InvertPermutation;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
constexpr size_t kInputRank = 1;

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8) {
    return true;
  }
#endif
  return false;
}

template <typename T>
bool ValuesInRange(const void *data, int64_t length) {
  const auto *values = reinterpret_cast<const T *>(data);
  for (int64_t i = 0; i < length; ++i) {
    const int64_t value = static_cast<int64_t>(values[i]);
    if (value < 0 || value >= length) {
      return false;
    }
  }
  return true;
}
}  // namespace

int InvertPermutationDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "invert_permutation expects one input and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "invert_permutation input/output tensor is null.";
    return RET_ERROR;
  }
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "invert_permutation unsupported input dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  if (output->data_type() != dtype) {
    MS_LOG(ERROR) << "invert_permutation output dtype differs from input.";
    return RET_ERROR;
  }
  if (input->shape().size() != kInputRank || output->shape() != input->shape()) {
    MS_LOG(ERROR) << "invert_permutation input/output must be 1D with identical shape.";
    return RET_ERROR;
  }
  if (input->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "invert_permutation input element num invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int InvertPermutationDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx]->data() == nullptr || out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "InvertPermutationDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int InvertPermutationDSPKernel::Prepare() { return RET_OK; }

int InvertPermutationDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "InvertPermutationDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "InvertPermutationDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const auto elems = input->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "InvertPermutationDSPKernel invalid length: " << elems;
    return RET_ERROR;
  }
  // UpdateWeights can overwrite constant tensors in place, so a stable address cannot prove the values are unchanged.
  bool values_in_range = false;
  switch (input->data_type()) {
    case kNumberTypeInt16:
      values_in_range = ValuesInRange<int16_t>(input->data(), elems);
      break;
    case kNumberTypeInt32:
      values_in_range = ValuesInRange<int32_t>(input->data(), elems);
      break;
#ifdef SUPPORT_FT78
    case kNumberTypeInt8:
      values_in_range = ValuesInRange<int8_t>(input->data(), elems);
      break;
#endif
    default:
      break;
  }
  if (!values_in_range) {
    MS_LOG(ERROR) << "InvertPermutationDSPKernel input contains a value outside [0, " << elems << ").";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = invert_permutation_func(in_ptr, out_ptr, static_cast<uint64_t>(elems), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_InvertPermutation, DSPKernelCreator<InvertPermutationDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_InvertPermutation, DSPKernelCreator<InvertPermutationDSPKernel>)

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_InvertPermutation, DSPKernelCreator<InvertPermutationDSPKernel>)
#endif
}  // namespace mindspore::kernel
