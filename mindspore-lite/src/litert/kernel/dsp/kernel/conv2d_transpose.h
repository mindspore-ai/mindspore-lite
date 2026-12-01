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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONV2D_TRANSPOSE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONV2D_TRANSPOSE_H_

#include "src/litert/kernel/cpu/nnacl_c/conv_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class Conv2dTransposeDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~Conv2dTransposeDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  // The parameter is read on every launch rather than kept from creation: a resized graph reaches Run
  // with tensors whose sizes no longer match what CheckSpecs saw.
  int Resolve();
  int CheckTensors() const;
  int CheckGeometry() const;
  // The padding and the sizes the padding implies are settled apart from the shapes they are read with,
  // so that each of the two stays small enough to follow.
  int CheckPads() const;
  int CheckSizes() const;
  static int64_t TransposedSize(int in_size, int kernel_size, int stride, int pad, int dilation);

  const lite::Tensor *Input() const;
  const lite::Tensor *Weight() const;
  const lite::Tensor *Bias() const;
  const lite::Tensor *Output() const;

  ConvParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONV2D_TRANSPOSE_H_
