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

#include "src/litert/kernel/dsp/kernel/neg.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Neg;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
const char *const kTensorNames[kTensorCount] = {"input", "output"};

bool IsSupportedNegDtype(TypeId dtype) {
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
  // The FT78 library negates 8-bit and 64-bit operands and pairs of doubles as well, and has no fp16 at all;
  // the widths are the ones its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int NegDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Neg kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Neg expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Neg expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Neg " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedNegDtype(data_type)) {
    MS_LOG(ERROR) << "Neg unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for both buffers, and a negation keeps the width it was read at: a
  // complex operand comes back complex with both of its parts flipped, a real one comes back real.
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Neg output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the device negates in the width it read.";
    return RET_ERROR;
  }
  // Neg has no second operand to broadcast against, so the result is described by the input alone.
  if (out_tensors_[kOutputIdx]->shape() != in_tensors_[kInputIdx]->shape()) {
    MS_LOG(ERROR) << "Neg output holds " << out_tensors_[kOutputIdx]->shape().size() << " ranks against the "
                  << in_tensors_[kInputIdx]->shape().size() << " of the input.";
    return RET_ERROR;
  }
  return RET_OK;
}

int NegDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is
  // one being set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "Neg invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int NegDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may skip
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "NegDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "NegDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(input->data()),
                                                 allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "NegDSPKernel device pointer for the "
                  << kTensorNames[static_cast<size_t>(missing - pointers.begin())] << " is null.";
    return RET_ERROR;
  }
  // The length counts operands, not the floats a complex operand is stored as; the device steps over the pair
  // itself once it is told the width is complex64. armc takes it as `unsigned long long`, the same type as
  // uint64_t on this target, the way abs.cc:70 hands it over.
  const auto elems = output->ElementsNum();
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = neg_func(pointers[0], pointers[1], length, static_cast<unsigned int>(core_mask_), dtype, mtype);
  // neg_func answers with the dsplib status codes; kSuccess is what its siblings check, and reading RET_OK here
  // only ever agreed because both are zero.
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "NegDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
// Complex operands are keyed by the pair width, which is what the device steps over as one element.
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, float64 and complex128. The widths the FT04 library does not negate, so they stay
// unregistered there rather than fall through to a device call that has nothing behind it.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Neg, DSPKernelCreator<NegDSPKernel>)
#endif
}  // namespace mindspore::kernel
