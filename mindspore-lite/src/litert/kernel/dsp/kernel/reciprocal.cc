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

#include "src/litert/kernel/dsp/kernel/reciprocal.h"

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
using mindspore::schema::PrimitiveType_Reciprocal;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
const char *const kTensorNames[kTensorCount] = {"input", "output"};

bool IsSupportedReciprocalDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  // The integer widths are left out on purpose. armc answers them in float -- its own cases allocate the output as
  // `sizeof(float)` per element and compare against 1.0f / x -- while this operator's result has to keep the integer
  // width of its input. Registering them would hand a graph integer values that are really float bit patterns.
  return false;
}
}  // namespace

int ReciprocalDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Reciprocal kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Reciprocal expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Reciprocal expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Reciprocal " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedReciprocalDtype(data_type)) {
    MS_LOG(ERROR) << "Reciprocal unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed over for both buffers: the device reads the operand in that width and writes the answer
  // back in the same one, so a result of another width would be a different operator.
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Reciprocal output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the reciprocal keeps the width it was read at.";
    return RET_ERROR;
  }
  // There is no second operand, so the result is described by the input alone.
  if (out_tensors_[kOutputIdx]->shape() != in_tensors_[kInputIdx]->shape()) {
    MS_LOG(ERROR) << "Reciprocal output shape holds " << out_tensors_[kOutputIdx]->ElementsNum()
                  << " elements against the " << in_tensors_[kInputIdx]->ElementsNum() << " of the input.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReciprocalDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is one being
  // set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "Reciprocal invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReciprocalDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and ReSize may run without a fresh
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "ReciprocalDSPKernel DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ReciprocalDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ReciprocalDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(input->data()),
                                                 allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "ReciprocalDSPKernel device pointer for the "
                  << kTensorNames[static_cast<size_t>(missing - pointers.begin())] << " is null.";
    return RET_ERROR;
  }
  // The length counts operands, not the floats a complex operand is stored as; the device steps over the pair once
  // it is told the width is complex64.
  const auto elems = output->ElementsNum();
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret =
    reciprocal_func(pointers[0], pointers[1], length, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ReciprocalDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

// Only the widths whose result keeps the width of its input are registered. The integer widths the library lists
// answer in float (see IsSupportedReciprocalDtype), so a graph with an integer operand stays on the CPU.
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Reciprocal, DSPKernelCreator<ReciprocalDSPKernel>)
// Complex operands are keyed by the pair width, which is what the device steps over as one element.
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Reciprocal, DSPKernelCreator<ReciprocalDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Reciprocal, DSPKernelCreator<ReciprocalDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: the widths the FT04 library does not take, so they stay unregistered there rather than fall through to
// a device call that has nothing behind it.
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Reciprocal, DSPKernelCreator<ReciprocalDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Reciprocal, DSPKernelCreator<ReciprocalDSPKernel>)
#endif
}  // namespace mindspore::kernel
