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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MUL_GRAD_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MUL_GRAD_H_

#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// MulGrad: in[0]=dy, in[1]=x1, in[2]=x2; out[0]=dx1, out[1]=dx2.
// dx1 = dy * x2 and dx2 = dy * x1, with broadcast over x1/x2 shapes (dy has the numpy broadcast shape).
// The SDK host wrapper pads the three shape arrays to a common rank, builds row-major strides and
// stages the shared scratch buffers; the broadcast gradient reduction itself runs on the device.
// The operator carries no attributes, so the kernel needs no parameter fields.
class MulGradDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~MulGradDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  // Run-time guards for invariants Run() directly indexes/dereferences; CheckSpecs may be skipped for dynamic shape.
  int CheckRunPreconditions();

 private:
  int CheckContract(bool require_data) const;
  int CheckOperands(bool require_data) const;
  int CheckDtypes() const;
  int CheckShapes() const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MUL_GRAD_H_
