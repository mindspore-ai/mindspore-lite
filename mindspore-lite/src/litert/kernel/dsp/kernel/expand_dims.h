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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_EXPAND_DIMS_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_EXPAND_DIMS_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class ExpandDimsDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~ExpandDimsDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckGeometry() const;
  // The axis the device is told to grow, counted from the front of the output.
  int ResolveAxis(size_t *axis) const;
  // Whether both shapes have been inferred. A graph whose shapes are still open reaches Prepare without
  // CheckSpecs having run, and the geometry is settled in Run for such a graph.
  bool ShapesAreSettled() const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_EXPAND_DIMS_H_
