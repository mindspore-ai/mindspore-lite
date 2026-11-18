/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_AVG_POOL_GRAD_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_AVG_POOL_GRAD_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Gradient of average pooling. The forward input only contributes its shape, the gradient of the pooled
// output is what gets spread back over the input plane: every input cell collects the share of each
// window it took part in.
class AvgPoolGradDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~AvgPoolGradDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckTensors() const;
  bool ShapesAreSettled() const;
  int ResolveGeometry();
  int CheckShapes() const;

  const lite::Tensor *ForwardInput() const;
  const lite::Tensor *ForwardOutput() const;
  const lite::Tensor *Gradient() const;
  const lite::Tensor *InputGrad() const;

  int batch_{0};
  int input_h_{0};
  int input_w_{0};
  int channel_{0};
  int window_h_{0};
  int window_w_{0};
  int output_h_{0};
  int output_w_{0};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_AVG_POOL_GRAD_H_
