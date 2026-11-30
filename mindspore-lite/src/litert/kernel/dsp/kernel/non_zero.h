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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_NON_ZERO_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_NON_ZERO_H_

#include <cstdint>
#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

class NonZeroDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~NonZeroDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  int CheckRunPreconditions();
  int InitNumBuffer();

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{nullptr};
  void *num_buffer_{nullptr};
  uint64_t num_device_ptr_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_NON_ZERO_H_
