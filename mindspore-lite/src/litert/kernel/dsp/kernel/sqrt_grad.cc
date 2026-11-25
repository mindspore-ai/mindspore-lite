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

#include "src/litert/kernel/dsp/kernel/sqrt_grad.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SqrtGrad;

namespace mindspore::kernel {

constexpr int kYIdx = 0;
constexpr int kDyIdx = 1;
constexpr int kDxIdx = 0;

static bool IsSupportedDtype(TypeId dtype) {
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

int SqrtGradDSPKernel::CheckSpecs() {
  // in[0]=y (forward sqrt output), in[1]=dy (upstream gradient), out[0]=dx.
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "sqrt_grad expects two inputs and one output.";
    return RET_ERROR;
  }
  const auto *y = in_tensors_[kYIdx];
  const auto *dy = in_tensors_[kDyIdx];
  const auto *dx = out_tensors_[kDxIdx];
  if (y == nullptr || dy == nullptr || dx == nullptr) {
    MS_LOG(ERROR) << "sqrt_grad input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(dx->data_type()) || y->data_type() != dx->data_type() || dy->data_type() != dx->data_type()) {
    MS_LOG(ERROR) << "sqrt_grad unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const auto y_elems = y->ElementsNum();
  if (y_elems <= 0 || dy->ElementsNum() != y_elems || dx->ElementsNum() != y_elems) {
    MS_LOG(ERROR) << "sqrt_grad element num mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SqrtGradDSPKernel::CheckRunPreconditions() {
  // CheckSpecs may be skipped for dynamic shape; re-run it here so Run never relies on it having executed.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_[kYIdx]->data() == nullptr || in_tensors_[kDyIdx]->data() == nullptr ||
      out_tensors_[kDxIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "SqrtGradDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SqrtGradDSPKernel::Prepare() { return RET_OK; }

int SqrtGradDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(in_tensors_[kYIdx]->ElementsNum());
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SqrtGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t y = allocator->GetDeviceMemPtr(in_tensors_[kYIdx]->data());
  const uint64_t dy = allocator->GetDeviceMemPtr(in_tensors_[kDyIdx]->data());
  const uint64_t dx = allocator->GetDeviceMemPtr(out_tensors_[kDxIdx]->data());
  if (y == 0 || dy == 0 || dx == 0) {
    MS_LOG(ERROR) << "SqrtGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(out_tensors_[kDxIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = sqrt_grad_func(y, dy, dx, length, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SqrtGrad, DSPKernelCreator<SqrtGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SqrtGrad, DSPKernelCreator<SqrtGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
