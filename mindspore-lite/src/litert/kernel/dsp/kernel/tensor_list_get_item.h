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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_GET_ITEM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_GET_ITEM_H_

#include <cstdint>
#include <vector>
#include "nnacl_c/tensorlist_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/tensorlist.h"

namespace mindspore::kernel {
// TensorListGetItem: in[0]=TensorList, in[1]=index (int32 scalar); out[0]=tensor (the list item at index).
// The device entry point copies the entry at `index` into the output buffer byte-wise, or zeroes the output
// when the entry's element type is unknown. The kernel resolves the item's dtype and byte size from the list
// entry and hands the two device pointers, the copy length and the item dtype to the wrapper.
class TensorListGetItemDSPKernel : public DSPKernel {
 public:
  TensorListGetItemDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                             const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<TensorListParameter *>(parameter)) {}
  ~TensorListGetItemDSPKernel() override = default;

  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckContract(bool require_data) const;
  int CheckTensors() const;
  int CheckParameter() const;
  int CheckOperands(bool require_data) const;
  int ReadIndex(int *index) const;
  int CheckIndex(int index) const;
  int PrepareOutput(lite::TensorList *input, const lite::Tensor *output, int index) const;
  struct DevicePtrs {
    bool unknown_entry{false};
    uint64_t src{0};
    uint64_t dst{0};
  };
  int ResolveDevicePtrs(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, lite::TensorList *input,
                        const lite::Tensor *output, int index, DevicePtrs *ptrs) const;
  TensorListParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TENSOR_LIST_GET_ITEM_H_
