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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_FROM_TENSOR_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_FROM_TENSOR_H_

#include <memory>
#include <vector>
#include "nnacl_c/tensorlist_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// TensorListFromTensor: in[0]=tensor of shape [N, ...], in[1]=element_shape (int32 vector); out[0]=TensorList.
// The device entry point splits the input into N slices along axis 0 and copies each slice into its output buffer;
// the kernel builds the output TensorList (element_shape, N sub-tensors of shape input.shape[1:]) and hands the
// slice device pointers to the wrapper. Behaviour matches CPU TensorListFromTensorCPUKernel.
class TensorListFromTensorDSPKernel : public DSPKernel {
 public:
  TensorListFromTensorDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                                const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<TensorListParameter *>(parameter)) {}
  ~TensorListFromTensorDSPKernel() override = default;

  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckContract(bool require_data) const;
  int CheckTensors() const;
  int CheckParameter() const;
  int CheckShapeMetadata(const lite::Tensor *shape) const;
  int CheckShapeValues(const lite::Tensor *input, const lite::Tensor *shape) const;
  int CheckOperands(bool require_data) const;
  int ValidateSlicing(int *slice_count, int *slice_elements) const;
  int PlanOutput(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, const std::vector<int> &element_shape,
                 int slice_count, int slice_elements) const;
  int CollectSlicePtrs(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, std::vector<uint64_t> *ptrs) const;
  TensorListParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_FROM_TENSOR_H_
