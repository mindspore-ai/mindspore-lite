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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONSTANT_OF_SHAPE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONSTANT_OF_SHAPE_H_

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class ConstantOfShapeDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~ConstantOfShapeDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  // The shape arrives as a tensor while the value arrives as an attribute, and the DSP is told only how
  // far to write, so nothing about the geometry needs to be kept between runs.
  int CheckTensors() const;
  // The value every element is filled with, as the float the device entry point takes. An output whose
  // value cannot be carried that way -- an int32 beyond the range a float holds exactly, an int8 without a
  // scale -- is refused here, which leaves the operator to the CPU.
  int FillValue(float *value) const;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_CONSTANT_OF_SHAPE_H_
