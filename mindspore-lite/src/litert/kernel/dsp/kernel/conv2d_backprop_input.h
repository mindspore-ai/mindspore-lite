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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONV2D_BACKPROP_INPUT_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONV2D_BACKPROP_INPUT_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class Conv2DBackpropInputDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~Conv2DBackpropInputDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  // The gradient is taken with respect to the input of a forward convolution, so the sizes the DSP
  // names input_* belong to this kernel's output and the ones it names output_* belong to its input.
  // ResolveGeometry settles them and runs from CheckSpecs at creation, from Prepare because
  // DSPKernel::ReSize only re-runs Prepare, and from Run because DSPKernelCreator skips CheckSpecs
  // while a shape is still unknown and because a resize may leave everything cached below behind.
  // The settings one axis of the forward conv is walked with. The two axes differ only in these numbers, so
  // they travel as one value rather than as six arguments.
  struct AxisSpan {
    int in_size;
    int kernel_size;
    int stride;
    int pad_begin;
    int pad_end;
    int dilation;
  };

  int ResolveGeometry();
  int CheckTensors() const;
  int CheckGeometry();
  int CheckWeight() const;
  // The forward conv output size of one axis, which is the spatial size of the gradient that comes in.
  static int ForwardOutSize(const AxisSpan &axis);

  const lite::Tensor *Dy() const;
  const lite::Tensor *Weight() const;
  const lite::Tensor *Dx() const;

  int batch_ = 0;
  int input_h_ = 0;
  int input_w_ = 0;
  int input_channel_ = 0;
  int output_h_ = 0;
  int output_w_ = 0;
  int output_channel_ = 0;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONV2D_BACKPROP_INPUT_H_
