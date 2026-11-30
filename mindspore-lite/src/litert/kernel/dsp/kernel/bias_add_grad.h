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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BIAS_ADD_GRAD_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BIAS_ADD_GRAD_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// BiasAddGrad: in[0]=dy, out[0]=db. The device folds every axis of dy but the last one into a vector as
// long as that axis, which is the axis the CPU kernel reads the channel off too. A dy whose last axis is
// not its channel cannot reach the device, because no output of the length the device needs describes it.
class BiasAddGradDSPKernel : public DSPKernel {
 public:
  BiasAddGradDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                       const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~BiasAddGradDSPKernel() override = default;
  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckGeometry() const;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BIAS_ADD_GRAD_H_
