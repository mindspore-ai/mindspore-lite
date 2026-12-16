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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_STACK_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_STACK_H_
#include <vector>
#include "nnacl_c/tensorlist_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"
namespace mindspore::kernel {
class TensorListStackDSPKernel : public DSPKernel {
 public:
  TensorListStackDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                           const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<TensorListParameter *>(parameter)) {}
  ~TensorListStackDSPKernel() override = default;

  int CheckSpecs() override;
  int Run() override;

 private:
  int ValidateContract() const;
  int ValidateTensorsAndMetadata() const;
  int ValidateOutputShape(int *tensor_num, size_t *element_count) const;
  int ValidateElements(int tensor_num, size_t element_count) const;
  int CheckRunPreconditions() const;
  TensorListParameter *param_{nullptr};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_STACK_H_
