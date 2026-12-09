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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_RESIZE_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_RESIZE_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// A bilinear resize of an NHWC tensor: the device builds the interpolation weights from the two shapes and the
// coordinate mode, then walks the output rows.
class ResizeDSPKernel : public DSPKernel {
 public:
  ResizeDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                  const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~ResizeDSPKernel() override = default;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckGeometry() const;
  int CheckAttributes() const;
  // The device numbers the methods and the coordinate modes its own way; these carry the Lite schema values over to it.
  int MapMethod(int method) const;
  int MapCoordinateMode(int mode) const;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_RESIZE_H_
