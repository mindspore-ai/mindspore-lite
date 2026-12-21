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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_STACK_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_STACK_H_

#include <cstdint>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Stack joins inputs of one shape into one tensor with a new axis at axis_. The device takes the shape of one
// input, the join axis and the input pointers, so the shape and the normalized axis are resolved here.
class StackDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Checks that the inputs share one shape and that the output is that shape with the join axis inserted.
  int ResolveGeometry();

  std::vector<int> input_shape_;
  // Reused between inferences: the device address array is only resized when the input count changes.
  std::vector<uint64_t> input_ptrs_;
  int axis_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_STACK_H_
