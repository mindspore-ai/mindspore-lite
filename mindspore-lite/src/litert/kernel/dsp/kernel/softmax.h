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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SOFTMAX_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SOFTMAX_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {

// Softmax along one axis: the device walks outer planes of inner_size elements and normalises along axis_size.
class SoftmaxDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SoftmaxDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int ResolveAxes();
  int CheckScratch(size_t bytes);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
  // The device sums the exponentials of one outer plane in this buffer, so it has to be device memory.
  void *sum_buffer_ = nullptr;
  size_t sum_bytes_ = 0;
  int axis_ = 0;
  int64_t inner_size_ = 1;
  int64_t outer_size_ = 1;
  int64_t axis_size_ = 1;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SOFTMAX_H_
