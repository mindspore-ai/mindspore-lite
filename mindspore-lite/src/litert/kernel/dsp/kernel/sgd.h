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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SGD_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SGD_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {

constexpr int64_t kSgdScalarElements = 1;

// Input order follows the Lite SGD primitive and the CPU reference kernel
// (src/litert/kernel/cpu/fp32_grad/sgd.cc). The weight tensor is updated in place, so the
// kernel never writes out_tensors_.
constexpr size_t kSgdWeightIdx = 0;
constexpr size_t kSgdGradientIdx = 1;
constexpr size_t kSgdLrIdx = 2;
constexpr size_t kSgdAccumulateIdx = 3;
constexpr size_t kSgdMomentIdx = 4;
constexpr size_t kSgdStatIdx = 5;

class SgdDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~SgdDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int MarkFirstStepDone(void *accumulate_host, const void *gradient_host, size_t tensor_bytes);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SGD_H_
