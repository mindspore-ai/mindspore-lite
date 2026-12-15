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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LAYER_NORM_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LAYER_NORM_FUSION_H_

#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "nnacl_c/layer_norm_parameter.h"

namespace mindspore::kernel {

// LayerNormFusion: in[0]=x, in[1]=gamma, in[2]=beta; out[0]=normalized x.
// begin_norm_axis splits x into [norm_outer, norm_inner], begin_params_axis splits
// gamma/beta into [param_outer, param_inner]; the device applies gamma/beta per
// parameter block, the same split the CPU kernel computes from the input shape.
class LayerNormFusionDSPKernel : public DSPKernel {
 public:
  LayerNormFusionDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                           const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {
    param_ = reinterpret_cast<LayerNormParameter *>(parameter);
  }
  ~LayerNormFusionDSPKernel() override = default;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  struct NormDims {
    int norm_inner{0};
    int norm_outer{0};
    int param_inner{0};
    int param_outer{0};
  };

  // Run-time guards for invariants Run() directly indexes/dereferences; CheckSpecs may be skipped for dynamic shape.
  int CheckRunPreconditions(NormDims *dims) const;

 private:
  int CheckContract(bool require_data) const;
  int CheckOperands(bool require_data) const;
  int CheckDtypes() const;
  int CheckShapes() const;
  int ResolveDims(NormDims *dims) const;

  LayerNormParameter *param_{nullptr};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LAYER_NORM_FUSION_H_
