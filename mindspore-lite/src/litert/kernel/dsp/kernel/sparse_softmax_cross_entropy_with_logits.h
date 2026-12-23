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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H_

#include <cstddef>
#include <memory>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {
constexpr size_t kSparseSoftmaxLogitsIdx = 0;
constexpr size_t kSparseSoftmaxLabelsIdx = 1;

// The sparse softmax cross entropy: softmax over the last axis of the logits, then either the mean loss or the
// gradient (probabilities minus the one-hot labels, divided by the batch), depending on the is_grad parameter.
class SparseSoftmaxCrossEntropyWithLogitsDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SparseSoftmaxCrossEntropyWithLogitsDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Settles the batch/class split from the logits shape.
  int ResolveShape();
  // Reads the labels and checks that each names a class of its row; the labels are only read at run time.
  int ValidateLabels() const;
  int EnsureScratch(size_t probs_bytes, size_t sum_bytes, size_t partial_bytes);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
  // The device writes the probabilities, the row sums and the partial losses into these buffers.
  void *probs_ = nullptr;
  size_t probs_bytes_ = 0;
  void *sum_data_ = nullptr;
  size_t sum_bytes_ = 0;
  void *partial_losses_ = nullptr;
  size_t partial_bytes_ = 0;
  int batch_size_ = 0;
  int num_classes_ = 0;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H_
