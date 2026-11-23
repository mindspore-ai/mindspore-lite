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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BATCH_NORM_GRAD_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BATCH_NORM_GRAD_H_

#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {
// Gradient of batch normalization. The forward pass left the channel means and the variances behind; the
// gradient turns them into the gradient of the input plus the gradients of the two learned channel
// vectors. The device wants the reciprocal square root of the variances, which is kept in a buffer of
// its own rather than written back into the variance tensor.
class BatchNormGradDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~BatchNormGradDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckTensors() const;
  int ResolveGeometry();
  int CheckStatisticVectors() const;
  int BuildReciprocalVariance();
  int ReserveReciprocalVariance(size_t bytes);
  void ReleaseReciprocalVariance();

  const lite::Tensor *Gradient() const;
  const lite::Tensor *Input() const;
  const lite::Tensor *Scale() const;
  const lite::Tensor *Mean() const;
  const lite::Tensor *Variance() const;
  const lite::Tensor *InputGrad() const;
  const lite::Tensor *ScaleGrad() const;
  const lite::Tensor *BiasGrad() const;

  int channel_{0};
  int unit_{0};
  // The shape is re-read on every Run, so the channel count can grow after the buffer was first handed
  // out. The bytes it was handed out for are kept beside the pointer, so a wider channel axis is caught
  // before anything is written past the end.
  void *invar_buf_{nullptr};
  size_t invar_buf_bytes_{0};
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BATCH_NORM_GRAD_H_
