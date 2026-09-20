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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_CPU_FP32_SCATTER_ELEMENTS_FP32_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_CPU_FP32_SCATTER_ELEMENTS_FP32_H_

#include <cstdint>
#include <vector>
#include "src/litert/lite_kernel.h"
#include "src/litert/kernel/cpu/base/scatter_nd_binary.h"
#include "nnacl_c/scatter_elements_parameter.h"

namespace mindspore::kernel {

class ScatterElementsCPUKernel : public LiteKernel {
 public:
  explicit ScatterElementsCPUKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                                    const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : LiteKernel(parameter, inputs, outputs, ctx) {
    param_ = reinterpret_cast<ScatterElementsParameter *>(parameter);
  }

  ~ScatterElementsCPUKernel() override = default;

  int Prepare() override;
  int ReSize() override;
  int Run() override;
  template <typename T>
  int ScatterElements(int task_id);
  template <typename T, typename I>
  int ScatterElementsImpl(int task_id);
  template <typename I>
  int Calculate(size_t *output_offset, size_t remain, size_t index, const I *indices);

 protected:
  ScatterElementsParameter *param_ = nullptr;
  int axis_{0};
  int input_axis_size_{0};
  int input_rank_{0};
  size_t indices_total_num_{1};
  std::vector<size_t> output_stride_{};
  std::vector<size_t> indices_stride_{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_CPU_FP32_SCATTER_ELEMENTS_FP32_H_
