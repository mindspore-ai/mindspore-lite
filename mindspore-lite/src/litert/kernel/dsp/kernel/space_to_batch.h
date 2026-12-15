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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPACE_TO_BATCH_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPACE_TO_BATCH_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
constexpr size_t kStbInputIdx = 0;
constexpr size_t kStbBlockIdx = 1;
constexpr size_t kStbPadIdx = 2;

// One kernel for both SpaceToBatch and SpaceToBatchND: the block sizes and paddings come from the
// parameter, or from the block and padding operands when the graph carries them at run time. The
// device blocks the H and W axes of an NHWC input, so the block description is two values wide.
class SpaceToBatchDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SpaceToBatchDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Reads the block and padding description, from the operands or from the parameter.
  int ReadDescription(std::array<int32_t, 2> *block, std::array<int32_t, 4> *padding) const;
  // Settles the geometry both device forms read.
  int ResolveGeometry();

  // Fixed blocks on purpose: Run resolves them again on every inference, so they must not allocate.
  std::array<int32_t, 4> in_shape_{};
  std::array<int32_t, 2> block_{};
  std::array<int32_t, 4> paddings_{};  // top, bottom, left, right
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPACE_TO_BATCH_H_
