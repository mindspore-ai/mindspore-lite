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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_FULL_CONNECTION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_FULL_CONNECTION_H_

#include <cstdint>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// A dense layer: the activations are read as rows, the weight as a matrix turned
// on its side, and the result is one row of outputs per row of activations, with
// an activation function applied on the way out.
class FullConnectionDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~FullConnectionDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // The three counts of the product, and the way the operands are read.
  int ResolveGeometry(int *rows, int *columns, int *depth) const;
  // The bias length, settled at creation so a tensor the device would walk past its end is left to the CPU.
  int CheckBias(int rows, int columns) const;
  int ResolveBias(int rows, int columns, uint64_t *bias_ptr, int *broadcast) const;
  int ResolveActCode(int *code) const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_FULL_CONNECTION_H_
