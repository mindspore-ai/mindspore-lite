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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_INSTANCE_NORM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_INSTANCE_NORM_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Normalization of every sample and channel of its own: the mean and the variance are taken over the units of one
// channel of one sample, and the result is scaled and shifted by that channel's own pair of vectors.
class InstanceNormDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~InstanceNormDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // The three counts the device walks the buffer with: the samples, the channels of a sample, and the units of one
  // channel.
  int ResolveGeometry(int *batch, int *channel, int *inner) const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_INSTANCE_NORM_H_
