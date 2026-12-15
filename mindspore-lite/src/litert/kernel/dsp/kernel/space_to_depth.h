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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPACE_TO_DEPTH_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPACE_TO_DEPTH_H_

#include <array>
#include <cstdint>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// The device reads the NHWC input as four axes, so the cached shape is a fixed array of that length.
constexpr int kSpaceToDepthRank = 4;

// Moves blocks of B x B spatial positions into the channel axis of an NHWC input.
class SpaceToDepthDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SpaceToDepthDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Settles the geometry the device reads and checks the output shape against it.
  int ResolveGeometry();

  // Fixed blocks on purpose: Run reads them on every inference, so they must not allocate.
  std::array<int32_t, kSpaceToDepthRank> in_shape_{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPACE_TO_DEPTH_H_
