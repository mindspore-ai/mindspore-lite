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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LRN_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LRN_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Local response normalization: every element is divided by a power of the mean square of the channel window around it,
// with the channel axis walked as the innermost run of the buffer.
class LRNDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~LRNDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // The length of one row and the number of rows the device walks the buffer with.
  int ResolveGeometry(int *channel, int *rows) const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LRN_H_
