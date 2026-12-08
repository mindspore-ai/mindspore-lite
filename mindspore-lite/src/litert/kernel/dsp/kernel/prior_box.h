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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_PRIOR_BOX_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_PRIOR_BOX_H_

#include <cstdint>
#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// The boxes one feature map asks for, resolved from the operator parameter and
// the shapes the graph carries. The device is told the feature map, the steps
// and the aspect ratios, and numbers the boxes in the order this geometry
// describes, so the same resolution serves the contract check and the run.
struct PriorBoxGeometry {
  int64_t fmap_h{0};
  int64_t fmap_w{0};
  float step_h{0.0f};
  float step_w{0.0f};
  // The ratios the device walks: the square one the operator always emits
  // first, then every ratio the parameter lists once, mirrored when flip asks
  // for it.
  std::vector<float> aspect_ratios;
  int64_t boxes_per_cell{0};
  int64_t box_count{0};
  // Floats the device writes, four coordinates per box.
  int64_t coordinate_count{0};
};

class PriorBoxDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~PriorBoxDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckParameter() const;
  int ResolveGeometry(PriorBoxGeometry *geometry) const;
  int ResolveSteps(PriorBoxGeometry *geometry) const;
  int WriteVariances(lite::Tensor *output, const PriorBoxGeometry &geometry) const;

  // The geometry and the size lists only change with the parameter and the shapes the graph carries, and ReSize goes
  // through Prepare (which resolves them again), so every Run reuses what the last Prepare settled instead of
  // rebuilding vectors and ratios on the inference path.
  bool geometry_ready_{false};
  PriorBoxGeometry geometry_;
  std::vector<float> min_sizes_;
  std::vector<float> max_sizes_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_PRIOR_BOX_H_
