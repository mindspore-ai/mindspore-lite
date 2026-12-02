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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BINARY_CROSS_ENTROPY_GRAD_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BINARY_CROSS_ENTROPY_GRAD_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class BinaryCrossEntropyGradDSPKernel : public DSPKernel {
 public:
  BinaryCrossEntropyGradDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                                  const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~BinaryCrossEntropyGradDSPKernel() override = default;
  int CheckSpecs() override;
  int Run() override;

 private:
  // The buffers the operator reads and writes, in the order the library call names them. Without a weight the
  // predictions stand in for it, so every check below walks buffers that exist.
  std::vector<const lite::Tensor *> Operands() const;
  // The contract is split by what each part looks at -- presence, width, layout -- so no single function
  // carries the whole walk and each stays within the length the repository's code check allows.
  int CheckTensors() const;
  int CheckWidths(const std::vector<const lite::Tensor *> &operands) const;
  int CheckLayout(const std::vector<const lite::Tensor *> &operands) const;
  int CheckOperands() const;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_BINARY_CROSS_ENTROPY_GRAD_H_
