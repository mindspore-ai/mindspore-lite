/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_INT8_HARD_TANH_INT8_CPU_KERNEL_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_INT8_HARD_TANH_INT8_CPU_KERNEL_H_

#include <vector>
#include <limits>
#include <algorithm>
#include "include/errorcode.h"
#include "src/litert/lite_kernel.h"
#include "nnacl_c/int8/hard_tanh_int8.h"

namespace mindspore::kernel {
class HardTanhInt8CPUKernel : public LiteKernel {
 public:
  HardTanhInt8CPUKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                        const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : LiteKernel(parameter, inputs, outputs, ctx) {}
  ~HardTanhInt8CPUKernel() override = default;

  int Prepare() override;
  int ReSize() override;
  int Run() override;

 public:
  int DoActivation(int task_id) const;

 private:
  int element_size_{0};
  int thread_count_{0};
  int thread_stride_{0};
  HardTanhQuantArg hard_tanh_quant_ = {};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CPU_INT8_HARD_TANH_INT8_CPU_KERNEL_H_
