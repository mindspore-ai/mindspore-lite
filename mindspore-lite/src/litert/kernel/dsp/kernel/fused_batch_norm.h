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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_FUSED_BATCH_NORM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_FUSED_BATCH_NORM_H_

#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Inference batch normalization with the scale and the shift kept as operands
// next to the statistics: every element is centred by its channel mean, divided
// by the square root of that channel's variance plus epsilon, then scaled and
// moved. Nothing is updated, so the running statistics stay as they arrived.
class FusedBatchNormDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~FusedBatchNormDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckTensors() const;
  int ResolveGeometry();
  int CheckOutputShape() const;

  int channel_{0};
  int unit_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_FUSED_BATCH_NORM_H_
