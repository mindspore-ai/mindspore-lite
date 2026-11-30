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

#include "src/litert/kernel/dsp/kernel/power_grad.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/pow_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_PowerGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kXIdx = 1;
constexpr size_t kDxIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
const char *const kTensorNames[kTensorCount] = {"dy", "x", "dx"};

bool IsSupportedPowerGradDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int PowerGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "PowerGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "PowerGrad expects " << kInputTensorCount << " inputs (dy, x), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "PowerGrad expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kDyIdx], in_tensors_[kXIdx],
                                                            out_tensors_[kDxIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "PowerGrad " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kDyIdx]->data_type();
  if (!IsSupportedPowerGradDtype(data_type)) {
    MS_LOG(ERROR) << "PowerGrad unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for all three buffers, which reads the gradient and the forward operand
  // with it and writes the result back in it.
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "PowerGrad " << kTensorNames[static_cast<size_t>(mismatched - tensors.begin())] << " has dtype "
                  << static_cast<int>((*mismatched)->data_type()) << " against the dy dtype "
                  << static_cast<int>(data_type) << "; the device reads all three as one type.";
    return RET_ERROR;
  }
  // The gradient is taken element by element against the forward operand it was computed with, so the two
  // describe the same layout, and the result repeats it.
  const auto &dy_shape = in_tensors_[kDyIdx]->shape();
  const auto &x_shape = in_tensors_[kXIdx]->shape();
  if (dy_shape != x_shape) {
    MS_LOG(ERROR) << "PowerGrad x holds " << x_shape.size() << " ranks against the " << dy_shape.size()
                  << " of dy, which the device does not align.";
    return RET_ERROR;
  }
  if (out_tensors_[kDxIdx]->shape() != dy_shape) {
    MS_LOG(ERROR) << "PowerGrad dx holds " << out_tensors_[kDxIdx]->shape().size() << " ranks against the "
                  << dy_shape.size() << " of dy.";
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is
  // one being set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kDxIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "PowerGrad invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int PowerGradDSPKernel::CheckSpecs() { return CheckOperands(); }

int PowerGradDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may skip
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<PowParameter *>(op_parameter_);
  auto *dy = in_tensors_[kDyIdx];
  auto *x = in_tensors_[kXIdx];
  auto *dx = out_tensors_[kDxIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "PowerGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {dy, x, dx};
  const auto without_data =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (without_data != tensors.end()) {
    MS_LOG(ERROR) << "PowerGradDSPKernel " << kTensorNames[static_cast<size_t>(without_data - tensors.begin())]
                  << " has no data.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {};
  std::transform(tensors.begin(), tensors.end(), pointers.begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto unbacked = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (unbacked != pointers.end()) {
    MS_LOG(ERROR) << "PowerGradDSPKernel device pointer " << static_cast<size_t>(unbacked - pointers.begin())
                  << " is null.";
    return RET_ERROR;
  }

  const auto elems = dx->ElementsNum();
  // armc takes the element count as `unsigned long long`, the same type as uint64_t on this target.
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  // power_grad_func answers with the dsplib status codes; kSuccess is what its siblings check, and reading
  // RET_OK here only ever agreed because both are zero.
  const auto ret = power_grad_func(pointers[0], pointers[1], pointers[2], length, param->power_, param->scale_,
                                   param->shift_, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "PowerGradDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_PowerGrad, DSPKernelCreator<PowerGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16. The device library takes no integer power gradient, so the widths stay unregistered.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_PowerGrad, DSPKernelCreator<PowerGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
