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

#include "src/litert/kernel/dsp/kernel/neg_grad.h"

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
using mindspore::schema::PrimitiveType_NegGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kDxIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
const char *const kTensorNames[kTensorCount] = {"dy", "dx"};

bool IsSupportedNegGradDtype(TypeId dtype) {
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
  // The gradient of neg takes the same widths as neg itself on the FT78 library, which has no fp16 at all; the
  // widths are the ones its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// The incoming gradient of a negation is not summed with anything, so it is read once and flipped once, in the
// width it arrived in.
int NegGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "NegGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "NegGrad expects " << kInputTensorCount << " input (dy), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "NegGrad expects " << kOutputTensorCount << " output (dx), got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kDyIdx], out_tensors_[kDxIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "NegGrad " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kDyIdx]->data_type();
  if (!IsSupportedNegGradDtype(data_type)) {
    MS_LOG(ERROR) << "NegGrad unsupported dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for both buffers, and a gradient keeps the width of the operand it is
  // taken of, which for neg is the width the forward kernel read.
  if (out_tensors_[kDxIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "NegGrad dx dtype " << static_cast<int>(out_tensors_[kDxIdx]->data_type())
                  << " against the dy dtype " << static_cast<int>(data_type)
                  << "; the device flips in the width it read.";
    return RET_ERROR;
  }
  // The gradient of neg is taken element by element, so it covers the incoming gradient exactly.
  if (out_tensors_[kDxIdx]->shape() != in_tensors_[kDyIdx]->shape()) {
    MS_LOG(ERROR) << "NegGrad dx holds " << out_tensors_[kDxIdx]->shape().size() << " ranks against the "
                  << in_tensors_[kDyIdx]->shape().size() << " of dy.";
    return RET_ERROR;
  }
  return RET_OK;
}

int NegGradDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is
  // one being set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kDxIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "NegGrad invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int NegGradDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may skip
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *dy = in_tensors_[kDyIdx];
  auto *dx = out_tensors_[kDxIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "NegGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (dy->data() == nullptr || dx->data() == nullptr) {
    MS_LOG(ERROR) << "NegGradDSPKernel dy or dx data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(dy->data()),
                                                 allocator->GetDeviceMemPtr(dx->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "NegGradDSPKernel device pointer for "
                  << kTensorNames[static_cast<size_t>(missing - pointers.begin())] << " is null.";
    return RET_ERROR;
  }
  // The length counts operands, not the floats a complex operand is stored as; the device steps over the pair
  // itself once it is told the width is complex64. armc takes it as `unsigned long long`, the same type as
  // uint64_t on this target, the way abs.cc:70 hands it over.
  const auto elems = dx->ElementsNum();
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = neg_grad_func(pointers[0], pointers[1], length, static_cast<unsigned int>(core_mask_), dtype, mtype);
  // neg_grad_func answers with the dsplib status codes; kSuccess is what its siblings check, and reading RET_OK
  // here only ever agreed because both are zero.
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "NegGradDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
// Complex gradients are keyed by the pair width, which is what the device steps over as one element.
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, float64 and complex128, the widths the FT04 library takes no neg gradient over.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_NegGrad, DSPKernelCreator<NegGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
