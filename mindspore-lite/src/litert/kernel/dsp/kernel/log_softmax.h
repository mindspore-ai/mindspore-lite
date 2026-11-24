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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LOG_SOFTMAX_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LOG_SOFTMAX_H_

#include <memory>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "nnacl_c/softmax_parameter.h"

namespace mindspore::kernel {

class LogSoftmaxDSPKernel : public DSPKernel {
 public:
  LogSoftmaxDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                      const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {
    param_ = reinterpret_cast<SoftmaxParameter *>(parameter);
  }
  ~LogSoftmaxDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  // Run-time guards for invariants Run() directly indexes/dereferences; CheckSpecs may be skipped for dynamic shape.
  int CheckRunPreconditions(int *axis);
  int InitBuffer(size_t elem_size, size_t count);
  void FreeBuffer();

  SoftmaxParameter *param_{nullptr};
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{nullptr};
  void *sum_data_buffer_{nullptr};
  size_t sum_data_elems_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LOG_SOFTMAX_H_
