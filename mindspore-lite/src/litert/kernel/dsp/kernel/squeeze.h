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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SQUEEZE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SQUEEZE_H_

#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Squeeze removes size-one axes; the data itself is unchanged, so the device kernel only copies it. The axes
// come from SqueezeParameter, which the infer also fills from the optional second int32 axis operand.
class SqueezeDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Checks that both shapes hold positive extents.
  int CheckShapeExtents() const;
  // Normalizes the squeeze axes and checks that each names an input axis.
  int CollectAxes(std::vector<int> *axes) const;
  // Checks the squeezed shape against the output tensor.
  int CheckSqueezedShape(const std::vector<int> &axes) const;
  // Checks the axes against the input shape and the squeezed shape against the output tensor.
  int ResolveShape();
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SQUEEZE_H_
