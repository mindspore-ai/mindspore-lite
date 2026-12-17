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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_H_

#include <cstddef>
#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {
constexpr size_t kSceglLogitsIdx = 0;
constexpr size_t kSceglLabelsIdx = 1;
constexpr size_t kSceglDlossIdx = 2;

// The gradient of the sigmoid cross entropy: (sigmoid(logits) - labels) scaled by the incoming gradient.
class SigmoidCrossEntropyWithLogitsGradDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SigmoidCrossEntropyWithLogitsGradDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckScratch(size_t bytes);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
  // The device kernel writes the un-scaled gradient here before it is multiplied by the incoming one.
  void *scratch_ = nullptr;
  size_t scratch_bytes_ = 0;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_H_
