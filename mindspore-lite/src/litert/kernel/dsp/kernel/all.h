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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ALL_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ALL_H_

#include <cstddef>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
constexpr size_t kAllInputIdx = 0;
constexpr size_t kAllOutputIdx = 0;

// All reduces every element with a logical AND and writes a single value. The schema only carries
// keep_dims, which decides whether the output is a scalar or keeps unit extents of the input rank.
class AllDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~AllDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ALL_H_
