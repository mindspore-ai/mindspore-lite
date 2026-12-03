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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_GATHER_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_GATHER_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Gather: in[0]=params, in[1]=indices, in[2]=axis, out[0]=the slices the indices pick out of params along
// that axis. The axis arrives as a tensor of its own, the way the operator is shaped in the graph, and the
// device picks up the axes it splices around the indices from the two shapes it is handed.
class GatherDSPKernel : public DSPKernel {
 public:
  GatherDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                  const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~GatherDSPKernel() override = default;
  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckGeometry() const;
  // The axis the gather runs along, with a negative one counted from the back the way the CPU kernel counts
  // it. A value outside the rank is refused through the return code, and the caller's axis is left alone.
  int ResolveAxis(int *axis) const;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_GATHER_H_
