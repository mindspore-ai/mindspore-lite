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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BIAS_ADD_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BIAS_ADD_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// BiasAdd: in[0]=x, in[1]=bias. The device walks x in flat order and adds bias[i mod C], C being the
// length of the bias, so the bias has to sit on the innermost axis of x. Anything the device cannot
// express this way is refused and stays with the CPU kernel, which broadcasts the same trailing shape.
class BiasAddDSPKernel : public DSPKernel {
 public:
  BiasAddDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                   const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~BiasAddDSPKernel() override = default;
  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckGeometry() const;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BIAS_ADD_H_
