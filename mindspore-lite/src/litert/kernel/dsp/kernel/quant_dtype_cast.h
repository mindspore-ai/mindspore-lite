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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_QUANT_DTYPE_CAST_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_QUANT_DTYPE_CAST_H_

#include <vector>

#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// A per-tensor affine cast between a real width and int8: the device quantizes with round(x / scale + zp) and
// saturates to the int8 range, and dequantizes with (q - zp) * scale.
class QuantDTypeCastDSPKernel : public DSPKernel {
 public:
  QuantDTypeCastDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                          const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~QuantDTypeCastDSPKernel() override = default;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int ResolveQuantParams(double *scale, int32_t *zero_point) const;
  bool HasSupportedDirections(TypeId src, TypeId dst) const;

  // The scale and the zero point only change with the tensors the graph carries, and ReSize goes through Prepare
  // (which resolves them again), so every Run reuses what the last Prepare settled instead of reading the quant
  // parameters twice per frame.
  bool params_ready_{false};
  double scale_{0.0};
  int32_t zero_point_{0};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_DSP_KERNEL_QUANT_DTYPE_CAST_H_
