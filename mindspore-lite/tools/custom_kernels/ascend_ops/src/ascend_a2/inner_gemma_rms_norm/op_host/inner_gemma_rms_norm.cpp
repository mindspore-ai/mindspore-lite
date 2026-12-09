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

/*!
 * \file inner_gemma_rms_norm.cpp
 * \brief Op prototype (op-def) for InnerGemmaRmsNorm — an optimized variant of the CANN built-in
 *        GemmaRmsNorm that also serves the residual add feeding it, selected by an attribute.
 *
 * The built-in kernel was measured (msprof) running a per-head 4D input at ~0.1TB/s — 7x slower
 * than its flat input case — because of its 4D tiling on the head axis. This "Inner" variant
 * treats the norm input as flat rows over
 * the LAST dim (rows = numel / H) with a two-stage fp32 WholeReduceSum square-sum, so the same
 * op serves the per-head q_norm/k_norm 4D tensors AND the flat hidden norms at full bandwidth.
 *
 * The residual chain in the decoder layers used to run a standalone Add node followed by this
 * norm. ``add_residual`` folds that add in: the kernel computes x1 + x2, writes the fp16-rounded
 * sum as the carried residual and norms that value, which is bitwise identical to the two-node
 * chain while dropping one full read of the residual stream and one launch per site.
 *
 * Interface (FLOAT16 only):
 *   x1      [., H]  fp16   norm operand (add_residual = 0) or residual operand
 *   x2      [., H]  fp16   residual operand (add_residual = 1); same tensor as x1 otherwise
 *   gamma   [H]     fp16   zero-centred norm weight; the kernel applies (1 + gamma)
 *   y       [., H]  fp16   = norm_in * rstd * (1 + gamma), rstd = rsqrt(mean(norm_in^2) + eps)
 *   sum     [., H]  fp16   = x1 + x2 (fp16 RNE), the carried residual; never written in pure mode
 *   rstd    [rows]  fp32   per-row rstd (deployment leaves this output dangling)
 *   epsilon attr      OPTIONAL float, default 1e-6
 *   add_residual attr OPTIONAL int, 0 = pure norm (default), 1 = add first
 *
 * Every input is REQUIRED because GE compares a Custom node's inputs against this OpDef exactly
 * at OM build: optional inputs are not an option. Pure norm sites therefore pass x1 twice and
 * leave the sum output dangling, the same contract fused_causal_conv_silu uses for conv_state.
 * Tiling rejects H > 4096 (the second reduce stage folds all <= 64 fp32 partial sums in one
 * repeat) and H <= 0; H need not be 32B aligned (row I/O uses DataCopyPad) but must be 8-aligned.
 */

#include "register/op_def_registry.h"

namespace ops {
class InnerGemmaRmsNorm : public OpDef {
 public:
  explicit InnerGemmaRmsNorm(const char *name) : OpDef(name) {
    this->Input("x1").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Input("x2").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

    this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).AutoContiguous();
    this->Output("sum").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).AutoContiguous();
    this->Output("rstd").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).AutoContiguous();

    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);
    this->Attr("add_residual").AttrType(OPTIONAL).Int(0);

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false);
    // Pure-AIV kernel (KERNEL_TYPE_AIV_ONLY): no cross-core sync, no softsync flag needed.
    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(InnerGemmaRmsNorm);  // register operator info library
}  // namespace ops
