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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_RESERVE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_RESERVE_H_

#include <memory>
#include <vector>
#include "nnacl_c/tensorlist_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// TensorListReserve: in[0]=element_shape (int32 vector), in[1]=num_elements (int32 scalar); out[0]=TensorList.
// The device entry point builds the list metadata (element shape size and dims, list shape size and value) in
// shared buffers; the kernel reads the metadata back, fills the output TensorList and reserves the elements the way
// the CPU kernel does.
class TensorListReserveDSPKernel : public DSPKernel {
 public:
  TensorListReserveDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                             const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<TensorListParameter *>(parameter)) {}
  ~TensorListReserveDSPKernel() override = default;

  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckContract(bool require_data) const;
  int CheckTensors() const;
  int CheckParameter() const;
  int CheckOperands(bool require_data) const;
  int ReadNumElements(int *num_elements) const;
  int StageShape(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, uint64_t *device_ptr,
                 void **uploaded) const;
  int CheckMetadata(const int *scratch, size_t shape_size, int num_elements) const;
  int InvokeDevice(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, void *scratch, uint64_t shape_device_ptr,
                   size_t shape_size, int num_elements);
  int ReadMetadata(const int *scratch, size_t shape_size, int num_elements, int *shape_value,
                   std::vector<int> *element_shape) const;
  int RunOnDevice(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, int num_elements);
  int ApplyOutput(int shape_value, const std::vector<int> &element_shape) const;
  TensorListParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_RESERVE_H_
