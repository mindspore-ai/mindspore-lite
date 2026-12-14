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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SLICE_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SLICE_FUSION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
constexpr size_t kSliceInputIdx = 0;
constexpr size_t kSliceBeginIdx = 1;
constexpr size_t kSliceSizeIdx = 2;
// The device reads the shape as at most eight axes, which is also the widest window a slice can name.
constexpr size_t kSliceMaxRank = 8;

// A window of the input named by the begin and size operands. Both are int32 vectors with one value per axis;
// a negative size means the rest of that axis, as in the nnacl slice kernel.
class SliceFusionDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SliceFusionDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Resolves the input shape and the begin/size operands into the fixed-size arrays, with negative sizes expanded.
  int ResolveWindow();

  // Fixed blocks on purpose: Run reads them on every inference, so they must not allocate.
  std::array<int32_t, kSliceMaxRank> in_shape_{};
  std::array<int32_t, kSliceMaxRank> begin_{};
  std::array<int32_t, kSliceMaxRank> size_{};
  size_t rank_ = 0;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SLICE_FUSION_H_
