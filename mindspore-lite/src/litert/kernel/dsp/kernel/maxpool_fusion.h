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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MAXPOOL_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MAXPOOL_FUSION_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// The window maximum, clipped into the interval the fused activation asks for: every output element is the largest
// activation its window covers, and then nothing below the lower bound or above the upper one.
class MaxPoolFusionDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~MaxPoolFusionDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckTensors() const;
  int ResolveGeometry();
  int ResolveClipBounds();
  int CheckOutputShape() const;

  int batch_{0};
  int input_h_{0};
  int input_w_{0};
  int channel_{0};
  int window_h_{0};
  int window_w_{0};
  int output_h_{0};
  int output_w_{0};
  float clip_lower_{0.0f};
  float clip_upper_{0.0f};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MAXPOOL_FUSION_H_
