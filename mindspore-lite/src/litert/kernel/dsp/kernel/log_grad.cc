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

#include "src/litert/kernel/dsp/kernel/log_grad.h"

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
using mindspore::schema::PrimitiveType_LogGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kXIdx = 1;
constexpr size_t kDxIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The tensors other than dy, each of which the device walks with the index it walks dy with.
constexpr size_t kFirstOperandAfterDy = 1;
const char *const kTensorNames[kTensorCount] = {"dy", "x", "dx"};

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// The gradient of log is taken element by element with nothing to broadcast: the device is handed one length and
// walks all three buffers with it, so the three have to cover the same elements in the same order.
int LogShapeDisagreement(const char *name, const std::vector<int> &got, const std::vector<int> &want) {
  const auto shared = std::min(got.size(), want.size());
  size_t dim = 0;
  while (dim < shared && got[dim] == want[dim]) {
    ++dim;
  }
  if (dim < shared) {
    MS_LOG(ERROR) << "LogGrad " << name << " holds " << got[dim] << " at dimension " << dim << " against the "
                  << want[dim] << " of dy.";
  } else {
    MS_LOG(ERROR) << "LogGrad " << name << " has rank " << got.size() << " against the rank " << want.size()
                  << " of dy.";
  }
  return RET_ERROR;
}

bool IsFloatingDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1,
// and DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes
// are final rather than trusted from creation.
int LogGradDSPKernel::Prepare() { return CheckSpecs(); }

int LogGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "LogGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "LogGrad expects " << kInputTensorCount << " inputs (dy, x), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "LogGrad expects " << kOutputTensorCount << " output (dx), got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kDyIdx], in_tensors_[kXIdx],
                                                            out_tensors_[kDxIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "LogGrad " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kDyIdx]->data_type();
  if (!IsFloatingDtype(data_type)) {
    MS_LOG(ERROR) << "LogGrad unsupported dtype: " << static_cast<int>(data_type)
                  << "; the derivative of log is only defined over the values log itself is taken of.";
    return RET_ERROR;
  }
  // The device is told a single dtype and reads the three buffers with it, so they cannot differ in width.
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "LogGrad " << kTensorNames[static_cast<size_t>(mismatched - tensors.begin())] << " has dtype "
                  << static_cast<int>((*mismatched)->data_type()) << " against the dy dtype "
                  << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int LogGradDSPKernel::CheckLayout() const {
  const auto &dy_shape = in_tensors_[kDyIdx]->shape();
  const auto &x_shape = in_tensors_[kXIdx]->shape();
  const auto &dx_shape = out_tensors_[kDxIdx]->shape();
  const std::array<const std::vector<int> *, kTensorCount> shapes = {&dy_shape, &x_shape, &dx_shape};
  const auto not_positive =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return !HasPositiveDims(*shape); });
  if (not_positive != shapes.end()) {
    MS_LOG(ERROR) << "LogGrad " << kTensorNames[static_cast<size_t>(not_positive - shapes.begin())]
                  << " has no axis at all, or one that is not positive.";
    return RET_ERROR;
  }
  // The device walks all three buffers with one length, so every operand covers the same elements in the same
  // order: it is the shape of dy, axis by axis, that x and dx both have to agree with.
  for (size_t i = kFirstOperandAfterDy; i < kTensorCount; ++i) {
    if (*shapes[i] != dy_shape) {
      return LogShapeDisagreement(kTensorNames[i], *shapes[i], dy_shape);
    }
  }
  const auto elems = out_tensors_[kDxIdx]->ElementsNum();
  // ElementsNum is an int64 product of the model's own dims, so the upper bound can hold: it is what
  // keeps a length the device cannot walk through out of log_grad_func, which takes a single count for
  // all three buffers.
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "LogGrad invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int LogGradDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckLayout();
}

int LogGradDSPKernel::Run() {
  // Checked again before any index is taken: the length handed to the device below is read off dx and
  // is only safe once CheckLayout has agreed that dy, x and dx describe the same number of elements.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *dy = in_tensors_[kDyIdx];
  auto *x = in_tensors_[kXIdx];
  auto *dx = out_tensors_[kDxIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "LogGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (dy->data() == nullptr || x->data() == nullptr || dx->data() == nullptr) {
    MS_LOG(ERROR) << "LogGradDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(dy->data()),
                                                       allocator->GetDeviceMemPtr(x->data()),
                                                       allocator->GetDeviceMemPtr(dx->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "LogGradDSPKernel " << kTensorNames[static_cast<size_t>(missing - pointers.begin())]
                  << " has no device address.";
    return RET_ERROR;
  }
  const auto elems = dx->ElementsNum();
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = log_grad_func(pointers[0], pointers[1], pointers[2], static_cast<uint64_t>(elems),
                                 static_cast<unsigned int>(core_mask_), dtype, mtype);
  // log_grad_func answers with the dsplib status codes; kSuccess is what its siblings check, and
  // reading RET_OK here only ever agreed because both are zero.
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "LogGradDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LogGrad, DSPKernelCreator<LogGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LogGrad, DSPKernelCreator<LogGradDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: fp64. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_LogGrad, DSPKernelCreator<LogGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
