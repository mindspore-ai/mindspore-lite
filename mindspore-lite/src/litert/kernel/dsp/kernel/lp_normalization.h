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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LP_NORMALIZATION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LP_NORMALIZATION_H_

#include <memory>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// LpNormalization parameter layout; the primitive carries the normalization axis and the norm
// order p. Defined here until the framework-side parameter/populate layer exists; the graph-side
// populate/infer registration is out of this kernel's scope.
typedef struct LpNormalizationParameter {
  OpParameter op_parameter_;
  int axis_;
  int p_;
} LpNormalizationParameter;

// LpNormalization: in[0]=input; out[0]=normalized input (same shape and dtype).
// The operator normalizes each row along the last axis:
//   norm = (sum(|x|^p) + epsilon)^(1/p), out = x / norm
// The device entry takes a [batch, channel, inner_size] view with gamma/beta affine parameters.
// This operator carries no affine inputs, so the row dimension becomes `channel` with gamma=1,
// beta=0 staged in device memory, and `inner_size` (the last axis) is the reduced dimension.
class LpNormalizationDSPKernel : public DSPKernel {
 public:
  LpNormalizationDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                           const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {
    param_ = reinterpret_cast<LpNormalizationParameter *>(parameter);
  }
  ~LpNormalizationDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  struct LpDims {
    int channel{0};
    int inner_size{0};
  };

  // Run-time guards for invariants Run() directly indexes/dereferences; CheckSpecs may be skipped for dynamic shape.
  int CheckRunPreconditions(LpDims *dims) const;

 private:
  int CheckContract(bool require_data) const;
  int CheckOperands(bool require_data) const;
  int CheckDtypes() const;
  int ResolveDims(LpDims *dims) const;
  int EnsureAffineBuffers(int channel, TypeId dtype);
  void FreeAffineBuffers();

  LpNormalizationParameter *param_{nullptr};
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{nullptr};
  void *gamma_buffer_{nullptr};
  void *beta_buffer_{nullptr};
  size_t affine_elems_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_LP_NORMALIZATION_H_
