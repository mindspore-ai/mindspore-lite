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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CUSTOM_EXTRACT_FEATURES_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CUSTOM_EXTRACT_FEATURES_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "src/litert/kernel/dsp/dsp_allocator.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// Input order follows the Lite CustomExtractFeatures primitive and its CPU kernel:
// in[0]=string tensor; out[0]=int32 label per string; out[1]=float32 weight per string.
constexpr size_t kCefInputIdx = 0;
constexpr size_t kCefLabelOutputIdx = 0;
constexpr size_t kCefWeightOutputIdx = 1;

class CustomExtractFeaturesDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~CustomExtractFeaturesDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOutputTensors(int string_num) const;
  int RunStrings(lite::Tensor *input, lite::Tensor *label_output, lite::Tensor *weight_output, int string_num);
  int EnsureBuffer(size_t required);
  void FreeBuffer();

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{nullptr};
  void *device_buffer_{nullptr};
  size_t device_buffer_size_{0};
  std::vector<char> hash_scratch_{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CUSTOM_EXTRACT_FEATURES_H_
