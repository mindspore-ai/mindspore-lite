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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_REVERSE_V2_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_REVERSE_V2_H_

#include <cstdint>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Reversal of whole axes: the axes to turn come in as a second operand, and every element is read from the position
// mirrored inside each of them.
class ReverseV2DSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~ReverseV2DSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // The axes counted from the front of the input, which is the form the device is told.
  int ResolveAxes(std::vector<int32_t> *axes) const;

  // Filled by CheckSpecs and reused by Run, so the axis operand is read once per step.
  std::vector<int32_t> axes_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_REVERSE_V2_H_
