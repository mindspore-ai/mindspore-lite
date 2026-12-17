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

#include "src/litert/kernel/dsp/kernel/reshape.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Reshape;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
// The operator carries the new shape either as a second, one-element-wide description or inside the primitive; only
// the first tensor is data either way.
constexpr size_t kMinInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kMaxInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// The contract compares exactly two buffers, the data input and the output; the optional shape tensor is not one of
// them. The count is kept apart from the input-count bound so that a later third input cannot leave a value-initialized
// null in the array and reject every legal Reshape.
constexpr size_t kCheckedTensorCount = 2;

bool IsSupportedReshapeDtype(TypeId dtype) {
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
  // The FT78 library moves the 8-bit and 64-bit widths as well; the list follows its operator_config.yaml.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int ReshapeDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Reshape kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < kMinInputTensorCount || in_tensors_.size() > kMaxInputTensorCount) {
    MS_LOG(ERROR) << "Reshape expects " << kMinInputTensorCount << " or " << kMaxInputTensorCount << " inputs, got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Reshape expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kCheckedTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Reshape input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedReshapeDtype(data_type)) {
    MS_LOG(ERROR) << "Reshape unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device copies elements in the width it is told; a result of another width would re-read every element.
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Reshape output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the elements keep the width they were read at.";
    return RET_ERROR;
  }
  // A reshape rearranges the same elements; a different count would leave part of the output untouched or run past
  // the input, which the device does not guard against.
  if (out_tensors_[kOutputIdx]->ElementsNum() != in_tensors_[kInputIdx]->ElementsNum()) {
    MS_LOG(ERROR) << "Reshape output holds " << out_tensors_[kOutputIdx]->ElementsNum() << " elements against the "
                  << in_tensors_[kInputIdx]->ElementsNum() << " of the input.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReshapeDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is one being
  // set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "Reshape invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReshapeDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and ReSize may run without a fresh
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ReshapeDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ReshapeDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, 2> pointers = {allocator->GetDeviceMemPtr(input->data()),
                                      allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "ReshapeDSPKernel device pointer " << static_cast<size_t>(missing - pointers.begin())
                  << " is null.";
    return RET_ERROR;
  }
  const auto elems = output->ElementsNum();
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = reshape_func(pointers[0], pointers[1], length, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ReshapeDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
// A complex operand is keyed by the pair width, which is the width the device steps over as one element.
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: the widths the FT04 library does not move, so they stay unregistered there rather than fall through to
// a device call that has nothing behind it.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Reshape, DSPKernelCreator<ReshapeDSPKernel>)
#endif
}  // namespace mindspore::kernel
