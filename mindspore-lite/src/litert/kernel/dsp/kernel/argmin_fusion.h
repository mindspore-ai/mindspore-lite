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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ARGMIN_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ARGMIN_FUSION_H_

#include <cstddef>
#include <memory>
#include "src/litert/kernel/dsp/dsp_allocator.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// ArgMinFusion reduces one axis to the top-k smallest indices, optionally with the selected values.
// Input order follows the Lite primitive and the CPU reference kernel (nnacl_c/kernel/arg_min_max.c).
constexpr size_t kArgMinInputIdx = 0;
constexpr int kArgMinMaxDims = 4;

class ArgMinFusionDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~ArgMinFusionDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int EnsureScratch(size_t required);
  void FreeScratch();
  int RunTwoByteTopKOne(const lite::Tensor *input, lite::Tensor *first_output, lite::Tensor *second_output, int axis);
  int RunTwoByteTopKTwo(const lite::Tensor *input, lite::Tensor *first_output, lite::Tensor *second_output, int axis);
  int RunDirect(const OpParameter *op_param, const lite::Tensor *input, lite::Tensor *first_output,
                lite::Tensor *second_output, int axis);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
  void *scratch_buffer_{nullptr};
  size_t scratch_size_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_ARGMIN_FUSION_H_
