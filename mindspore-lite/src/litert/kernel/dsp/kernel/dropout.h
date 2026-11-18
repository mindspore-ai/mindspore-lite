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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DROPOUT_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DROPOUT_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Forward dropout with a mask the graph already carries: the device scales y = x * mask / keep_prob, the
// same expression the backward pass divides by, so the two agree element by element. The training form of
// the operator, which draws the mask itself and returns it as a second output, has no counterpart on the
// device and is refused so that the scheduler keeps it on the CPU kernel.
class DropoutDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckTensors() const;
  int ResolveScale();

  float scale_{0.0f};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DROPOUT_H_
