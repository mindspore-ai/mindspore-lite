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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SMOOTH_L1_LOSS_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SMOOTH_L1_LOSS_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
constexpr size_t kSmoothL1PredictIdx = 0;
constexpr size_t kSmoothL1TargetIdx = 1;

// Elementwise smooth L1 loss between the prediction and the target, with the transition point read from the parameter.
class SmoothL1LossDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SmoothL1LossDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SMOOTH_L1_LOSS_H_
