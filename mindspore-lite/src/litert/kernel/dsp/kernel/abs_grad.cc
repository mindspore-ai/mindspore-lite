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

#include "src/litert/kernel/dsp/kernel/abs_grad.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_AbsGrad;

namespace mindspore::kernel {

// Framework AbsGrad (op_def yaml) inputs: in[0]=x, in[1]=dout(dy).
constexpr int kXIdx = 0;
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

int AbsGradDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "abs_grad expects two inputs and one output.";
    return RET_ERROR;
  }
  const auto *dy = in_tensors_[kDyIdx];
  const auto *x = in_tensors_[kXIdx];
  const auto *dx = out_tensors_[kDxIdx];
  if (dy == nullptr || x == nullptr || dx == nullptr) {
    MS_LOG(ERROR) << "abs_grad input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(dx->data_type()) || dy->data_type() != dx->data_type() || x->data_type() != dx->data_type()) {
    MS_LOG(ERROR) << "abs_grad unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const auto dy_elems = dy->ElementsNum();
  if (dy_elems <= 0 || x->ElementsNum() != dy_elems || dx->ElementsNum() != dy_elems) {
    MS_LOG(ERROR) << "abs_grad element num mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int AbsGradDSPKernel::CheckRunPreconditions() {
  // CheckSpecs may be skipped for dynamic shape; re-run it here so Run never relies on it having executed.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_[kDyIdx]->data() == nullptr || in_tensors_[kXIdx]->data() == nullptr ||
      out_tensors_[kDxIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "AbsGradDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int AbsGradDSPKernel::Prepare() { return RET_OK; }

int AbsGradDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(in_tensors_[kDyIdx]->ElementsNum());
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "AbsGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t dy = allocator->GetDeviceMemPtr(in_tensors_[kDyIdx]->data());
  const uint64_t x = allocator->GetDeviceMemPtr(in_tensors_[kXIdx]->data());
  const uint64_t dx = allocator->GetDeviceMemPtr(out_tensors_[kDxIdx]->data());
  if (dy == 0 || x == 0 || dx == 0) {
    MS_LOG(ERROR) << "AbsGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(out_tensors_[kDxIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = abs_grad_func(dy, x, dx, length, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_AbsGrad, DSPKernelCreator<AbsGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_AbsGrad, DSPKernelCreator<AbsGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
