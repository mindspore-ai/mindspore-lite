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

#include "src/litert/kernel/dsp/kernel/rsqrt_grad.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_RsqrtGrad;

namespace mindspore::kernel {

constexpr int kIn0Idx = 0;
constexpr int kIn1Idx = 1;
constexpr int kOutIdx = 0;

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

int RsqrtGradDSPKernel::CheckSpecs() {
  // Input order follows Lite CPU: out = -0.5 * in[0]^3 * in[1]; SDK signature is (in0, in1, out, ...).
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "rsqrt_grad expects two inputs and one output.";
    return RET_ERROR;
  }
  const auto *in0 = in_tensors_[kIn0Idx];
  const auto *in1 = in_tensors_[kIn1Idx];
  const auto *out = out_tensors_[kOutIdx];
  if (in0 == nullptr || in1 == nullptr || out == nullptr) {
    MS_LOG(ERROR) << "rsqrt_grad input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(out->data_type()) || in0->data_type() != out->data_type() ||
      in1->data_type() != out->data_type()) {
    MS_LOG(ERROR) << "rsqrt_grad unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const auto elems = in0->ElementsNum();
  if (elems <= 0 || in1->ElementsNum() != elems || out->ElementsNum() != elems) {
    MS_LOG(ERROR) << "rsqrt_grad element num mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int RsqrtGradDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_[kIn0Idx]->data() == nullptr || in_tensors_[kIn1Idx]->data() == nullptr ||
      out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "RsqrtGradDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int RsqrtGradDSPKernel::Prepare() { return RET_OK; }

int RsqrtGradDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(in_tensors_[kIn0Idx]->ElementsNum());
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "RsqrtGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t in0 = allocator->GetDeviceMemPtr(in_tensors_[kIn0Idx]->data());
  const uint64_t in1 = allocator->GetDeviceMemPtr(in_tensors_[kIn1Idx]->data());
  const uint64_t out = allocator->GetDeviceMemPtr(out_tensors_[kOutIdx]->data());
  if (in0 == 0 || in1 == 0 || out == 0) {
    MS_LOG(ERROR) << "RsqrtGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(out_tensors_[kOutIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = rsqrt_grad_func(in0, in1, out, length, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_RsqrtGrad, DSPKernelCreator<RsqrtGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_RsqrtGrad, DSPKernelCreator<RsqrtGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
