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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H_

#include <cstddef>
#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {
constexpr size_t kSoftmaxCrossLogitsIdx = 0;
constexpr size_t kSoftmaxCrossLabelsIdx = 1;

// The softmax cross entropy with dense one-hot labels: softmax over the last axis, then the loss per row and,
// when the graph asks for it, the gradient (probabilities minus the labels).
class SoftmaxCrossEntropyWithLogitsDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SoftmaxCrossEntropyWithLogitsDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckTensorTypes(const lite::Tensor *logits, const lite::Tensor *labels, const lite::Tensor *loss) const;
  int CheckTensorShapes(const lite::Tensor *logits, const lite::Tensor *labels, const lite::Tensor *loss) const;
  int CheckData() const;
  int EnsureAllocator();
  int ResolveShape();
  int EnsureScratch(size_t probs_bytes, size_t grads_bytes, size_t sum_bytes);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
  void *probs_ = nullptr;
  size_t probs_bytes_ = 0;
  // The device only writes grads when the graph asks for them; without a grads output it is handed a
  // one-element placeholder from this block.
  void *grads_scratch_ = nullptr;
  size_t grads_bytes_ = 0;
  void *sum_data_ = nullptr;
  size_t sum_bytes_ = 0;
  int batch_size_ = 0;
  int num_classes_ = 0;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H_
