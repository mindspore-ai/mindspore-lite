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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_SET_ITEM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_SET_ITEM_H_

#include <cstdint>
#include <memory>
#include <vector>
#include "nnacl_c/tensorlist_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/tensorlist.h"

namespace mindspore::kernel {
// TensorListSetItem: in[0]=TensorList, in[1]=index (int32 scalar), in[2]=value tensor; out[0]=TensorList.
// The device entry point walks the list entries: output[i] receives a byte copy of value when i == index and
// of input[i] otherwise, with per-entry byte sizes. The kernel builds the output TensorList (sub-tensor shapes
// from the input's entries and the value, element_shape merged as the CPU kernel does) and hands the input,
// value and output device pointers plus copy sizes to the wrapper.
class TensorListSetItemDSPKernel : public DSPKernel {
 public:
  TensorListSetItemDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                             const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<TensorListParameter *>(parameter)) {}
  ~TensorListSetItemDSPKernel() override = default;

  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckContract(bool require_data) const;
  int CheckTensors() const;
  int CheckParameter() const;
  int CheckOperands(bool require_data) const;
  int CheckEntries(lite::TensorList *list, const lite::Tensor *index, const lite::Tensor *value,
                   bool require_data) const;
  int ReadIndex(int *index) const;
  int CheckIndex(int index) const;
  int BuildOutputShapes(lite::TensorList *input, const lite::Tensor *value, int index,
                        std::vector<std::vector<int>> *tensor_shapes) const;
  int CheckElementShape(lite::TensorList *list, const lite::Tensor *value) const;
  int PlanOutput(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, lite::TensorList *input,
                 const lite::Tensor *value, int index) const;
  int CollectDeviceArrays(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, lite::TensorList *output,
                          std::vector<uint64_t> *in_ptrs, std::vector<uint64_t> *out_ptrs) const;
  int BuildCopySizes(lite::TensorList *input, const lite::Tensor *value, int index, std::vector<int> *copy_sizes) const;
  TensorListParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_SET_ITEM_H_
