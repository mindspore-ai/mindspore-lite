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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BROADCAST_TO_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BROADCAST_TO_H_

#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class BroadcastToDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~BroadcastToDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  // The two shapes broadcast_to_func copies element by element. They are settled from the tensors
  // rather than from BroadcastToParameter, because the target shape may arrive as an attribute or as
  // a second input tensor and inference has already resolved both into the output shape.
  // ResolveGeometry runs from CheckSpecs at creation, from Prepare because DSPKernel::ReSize only
  // re-runs Prepare, and from Run because DSPKernelCreator skips CheckSpecs while a shape is still
  // unknown and because a resize may leave everything cached below behind.
  int ResolveGeometry();
  int CheckTensors() const;
  int CheckBroadcastRule() const;

  const lite::Tensor *Input() const;
  const lite::Tensor *Output() const;

  std::vector<int> input_shape_;
  std::vector<int> output_shape_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BROADCAST_TO_H_
