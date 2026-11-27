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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_UNIFORM_REAL_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_UNIFORM_REAL_H_

#include <vector>
#include <string>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "nnacl_c/random_parameter.h"

namespace mindspore::kernel {

class UniformRealDSPKernel : public DSPKernel {
 public:
  UniformRealDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                       const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx),
        seed_(parameter == nullptr ? 0 : reinterpret_cast<RandomParam *>(parameter)->seed_),
        seed2_(parameter == nullptr ? 0 : reinterpret_cast<RandomParam *>(parameter)->seed2_) {}
  ~UniformRealDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  int CheckRunPreconditions();

  int seed_{0};
  int seed2_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_UNIFORM_REAL_H_
