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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TOPK_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TOPK_FUSION_H_
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "nnacl_c/fp32/topk_fp32.h"
namespace mindspore::kernel {
class TopKFusionDSPKernel : public DSPKernel {
 public:
  TopKFusionDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                      const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<TopkParameter *>(parameter)) {}
  ~TopKFusionDSPKernel() override = default;
  int CheckSpecs() override;
  int Run() override;

 protected:
  // Run-time guards for invariants Run() directly indexes/dereferences; CheckSpecs may be skipped for dynamic shape.
  int CheckRunPreconditions(int *axis, int *k) const;

 private:
  int ValidateContract(int *axis, int *k) const;
  int ValidateTensorsAndMetadata() const;
  int ResolveAxisAndK(int *axis, int *k) const;
  TopkParameter *param_{nullptr};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TOPK_FUSION_H_
