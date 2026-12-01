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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DECONV2D_GRAD_FILTER_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DECONV2D_GRAD_FILTER_H_

#include "src/litert/kernel/cpu/nnacl_c/conv_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class DeConv2DGradFilterDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~DeConv2DGradFilterDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  // The filter is read off the tensors at every launch: the geometry of the conv it is the gradient of
  // lives in the shapes of the gradient and of the input, not in the parameter.
  int Resolve();
  int CheckTensors() const;
  // The walk over the windows is settled here, and with it the extents Run passes over, so this is not a
  // read-only check.
  int CheckGeometry();
  static int64_t TransposedSize(int in_size, int kernel_size, int stride, int pad, int dilation);

  const lite::Tensor *Gradient() const;
  const lite::Tensor *Input() const;
  const lite::Tensor *Filter() const;

  ConvParameter *param_{nullptr};
  int batch_{0};
  int input_h_{0};
  int input_w_{0};
  int input_channel_{0};
  int output_h_{0};
  int output_w_{0};
  int output_channel_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DECONV2D_GRAD_FILTER_H_
