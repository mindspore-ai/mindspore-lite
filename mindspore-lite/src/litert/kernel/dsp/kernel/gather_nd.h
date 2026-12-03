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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_GATHER_ND_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_GATHER_ND_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// GatherNd: in[0]=params, in[1]=indices, out[0]=the slices the tuples of indices pick out. Each index
// tuple names one position along each of the leading axes of params, and what is left of the params shape
// below those axes follows the tuples.
class GatherNdDSPKernel : public DSPKernel {
 public:
  GatherNdDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                    const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~GatherNdDSPKernel() override = default;
  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckGeometry() const;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_GATHER_ND_H_
