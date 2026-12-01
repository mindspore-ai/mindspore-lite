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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DEPTH_TO_SPACE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DEPTH_TO_SPACE_H_

#include <cstdint>

#include "nnacl_c/depth_to_space_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class DepthToSpaceDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~DepthToSpaceDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  // depth_to_space_func is handed the shape of the input and works the shape of the output out of it, so
  // the only thing to keep is the read of the parameter.
  int CheckTensors() const;
  int CheckGeometry() const;
  static int64_t BlockedOutSize(int in_size, int block_size);

  const lite::Tensor *Input() const;
  const lite::Tensor *Output() const;

  DepthToSpaceParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_DEPTH_TO_SPACE_H_
