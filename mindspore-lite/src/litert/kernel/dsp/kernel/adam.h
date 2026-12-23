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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ADAM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ADAM_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include "src/litert/kernel/dsp/dsp_allocator.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// Input order follows the Lite Adam primitive and the CPU reference kernel
// (src/litert/kernel/cpu/fp32_grad/adam.cc). The weight, moments and gradient are updated in place.
constexpr size_t kAdamInputCount = 10;
constexpr size_t kAdamWeightIdx = 0;
constexpr size_t kAdamMoment1stIdx = 1;
constexpr size_t kAdamMoment2ndIdx = 2;
constexpr size_t kAdamBeta1PowerIdx = 3;
constexpr size_t kAdamBeta2PowerIdx = 4;
constexpr size_t kAdamLearningRateIdx = 5;
constexpr size_t kAdamBeta1Idx = 6;
constexpr size_t kAdamBeta2Idx = 7;
constexpr size_t kAdamEpsilonIdx = 8;
constexpr size_t kAdamGradientIdx = 9;
constexpr size_t kAdamOutputIdx = 0;
constexpr int64_t kAdamScalarElements = 1;

class AdamDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~AdamDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ADAM_H_
