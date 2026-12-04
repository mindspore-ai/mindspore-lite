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

#include "src/litert/kernel/dsp/kernel/transpose.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Transpose;

namespace mindspore::kernel {
namespace {
constexpr size_t kDataIdx = 0;
constexpr size_t kPermIdx = 1;
constexpr size_t kOutIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr int kPermRank = 1;
constexpr size_t kMaxRank = 8;
constexpr int kRank3 = 3;
constexpr int kDefaultPermSize4 = 4;

bool IsSupportedTransposeDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 ||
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

bool AreDimsPositive(const std::vector<int> &shape) {
  return !shape.empty() && std::all_of(shape.begin(), shape.end(), [](int dim) { return dim > 0; });
}

bool IsValidPermutation(const std::vector<int> &perm) {
  std::vector<bool> seen(perm.size(), false);
  for (const int axis : perm) {
    if (axis < 0 || axis >= static_cast<int>(perm.size()) || seen[axis]) {
      return false;
    }
    seen[axis] = true;
  }
  return true;
}

bool ResolvePermutation(const lite::Tensor *perm_tensor, int rank, std::vector<int> *perm) {
  if (perm_tensor->data_type() != kNumberTypeInt32) {
    return false;
  }
  const auto perm_shape = perm_tensor->shape();
  if (perm_shape.size() != kPermRank || perm_shape[0] < 0) {
    return false;
  }
  const int perm_size = perm_shape[0];
  perm->resize(rank);
  if (perm_size == 0) {
    for (int i = 0; i < rank; ++i) {
      (*perm)[i] = rank - i - 1;
    }
    return true;
  }
  // A rank-3 tensor may carry the default 4-D permutation; the framework rewrites it to {0, 2, 1}.
  if (rank == kRank3 && perm_size == kDefaultPermSize4) {
    (*perm)[0] = 0;
    (*perm)[1] = 2;
    (*perm)[2] = 1;
    return true;
  }
  if (perm_size != rank) {
    return false;
  }
  const auto *perm_data = reinterpret_cast<const int32_t *>(perm_tensor->data());
  if (perm_data == nullptr) {
    return false;
  }
  perm->assign(perm_data, perm_data + rank);
  return IsValidPermutation(*perm);
}

bool ComputeStrides(const std::vector<int> &shape, std::vector<int> *strides) {
  strides->assign(shape.size(), 1);
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] <= 0 || stride > INT_MAX / shape[i]) {
      return false;
    }
    (*strides)[i] = static_cast<int>(stride);
    stride *= shape[i];
  }
  return true;
}

int ValidateContract(const lite::Tensor *input, const lite::Tensor *perm_tensor, const lite::Tensor *output,
                     std::vector<int> *perm) {
  if (!IsSupportedTransposeDtype(input->data_type())) {
    MS_LOG(ERROR) << "transpose unsupported input dtype: " << static_cast<int>(input->data_type());
    return RET_ERROR;
  }
  if (output->data_type() != input->data_type()) {
    MS_LOG(ERROR) << "transpose output dtype differs from input.";
    return RET_ERROR;
  }
  const auto input_shape = input->shape();
  const int rank = static_cast<int>(input_shape.size());
  if (rank <= 0 || static_cast<size_t>(rank) > kMaxRank || !AreDimsPositive(input_shape)) {
    MS_LOG(ERROR) << "transpose input rank or dimensions invalid: rank=" << rank;
    return RET_ERROR;
  }
  if (!ResolvePermutation(perm_tensor, rank, perm)) {
    MS_LOG(ERROR) << "transpose perm tensor is not a supported int32 permutation.";
    return RET_ERROR;
  }
  std::vector<int> expected_shape(rank);
  for (int i = 0; i < rank; ++i) {
    expected_shape[i] = input_shape[(*perm)[i]];
  }
  if (output->shape() != expected_shape) {
    MS_LOG(ERROR) << "transpose output shape does not match the resolved permutation.";
    return RET_ERROR;
  }
  std::vector<int> input_strides;
  if (!ComputeStrides(input_shape, &input_strides)) {
    MS_LOG(ERROR) << "transpose shape exceeds the device index range.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int TransposeDSPKernel::ValidateTensors(bool require_data) const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "transpose param is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount || out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "transpose expects two inputs and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *perm_tensor = in_tensors_[kPermIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || perm_tensor == nullptr || output == nullptr ||
      (require_data && (input->data() == nullptr || output->data() == nullptr))) {
    MS_LOG(ERROR) << "transpose input, perm or output tensor is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TransposeDSPKernel::CheckSpecs() {
  if (ValidateTensors(false) != RET_OK) {
    return RET_ERROR;
  }
  std::vector<int> perm;
  return ValidateContract(in_tensors_[kDataIdx], in_tensors_[kPermIdx], out_tensors_[kOutIdx], &perm);
}

int TransposeDSPKernel::Run() {
  if (ValidateTensors(true) != RET_OK) {
    return RET_ERROR;
  }
  std::vector<int> perm;
  if (ValidateContract(in_tensors_[kDataIdx], in_tensors_[kPermIdx], out_tensors_[kOutIdx], &perm) != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TransposeDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TransposeDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "TransposeDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const auto input_shape = input->shape();
  auto output_shape = output->shape();
  std::vector<int> input_strides;
  std::vector<int> output_strides;
  if (!ComputeStrides(input_shape, &input_strides) || !ComputeStrides(output_shape, &output_strides)) {
    MS_LOG(ERROR) << "TransposeDSPKernel shape exceeds the device index range.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = transpose_func(in_ptr, out_ptr, output_shape.data(), perm.data(), input_strides.data(),
                                 output_strides.data(), static_cast<int>(input_shape.size()), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Transpose, DSPKernelCreator<TransposeDSPKernel>)
#endif
}  // namespace mindspore::kernel
