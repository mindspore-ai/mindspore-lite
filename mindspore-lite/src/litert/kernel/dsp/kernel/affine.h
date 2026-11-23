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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_AFFINE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_AFFINE_H_

#include <memory>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "nnacl_c/affine_parameter.h"

namespace mindspore::kernel {

class AffineDSPKernel : public DSPKernel {
 public:
  AffineDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                  const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {
    param_ = reinterpret_cast<AffineParameter *>(parameter);
  }
  ~AffineDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  int InitBuffers(size_t elem_size, int rows, int dim, int o);
  int ResolveShape(int *a, int *b, int *o, int *rows, int *dim);
  int CheckShapes();
  void FreeBuffers();

  AffineParameter *param_{nullptr};
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{nullptr};
  void *full_input_buffer_{nullptr};
  void *increment_input_buffer_{nullptr};
  void *increment_output_buffer_{nullptr};
  void *previous_output_buffer_{nullptr};
  size_t full_input_elems_{0};
  size_t increment_input_elems_{0};
  size_t increment_output_elems_{0};
  size_t previous_output_elems_{0};
  bool is_full_run_{true};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_AFFINE_H_
