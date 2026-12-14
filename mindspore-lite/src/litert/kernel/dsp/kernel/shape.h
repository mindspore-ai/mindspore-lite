/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SHAPE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SHAPE_H_

#include <cstdint>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// The shape of the operand, written out as int32 values. The device reads the shape from device memory, so the kernel
// keeps one scratch buffer of it that is filled once and freed with the kernel.
class ShapeDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~ShapeDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int FillShapeBuffer();

  void *shape_buffer_ = nullptr;
  size_t shape_bytes_ = 0;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SHAPE_H_
