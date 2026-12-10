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
 * \file fused_qk_norm_rope_bsh.cpp
 * \brief Op prototype (op-def) for FusedQKNormRopeBSH (A2 / arch22, AIV-only).
 *
 * A2/arch22 counterpart of the Atlas 300I Duo FusedQKNormRopeBSH: the same flat-BSH interface
 * and half-form rotary tables, with a vector schedule that serves A2 (D up to 256, partial
 * RoPE) instead of the 300IDUO scatter route.
 *
 * One vector kernel replacing the per-head qk-norm + partial-RoPE chain
 *   per-head RMSNorm(q) + per-head RMSNorm(k) + 2 Transposes +
 *   Slice/Concat/Neg/Add/Mul/Add (partial NeoX RoPE)
 * inside every full-attention layer.
 *
 * Interface (fp16 in, fp16 out, ND end to end, no TransData at either site):
 *   q       [M..., Hq*D]    fp16   q projection output, head-major within the row
 *   k       [M..., Hkv*D]   fp16   k projection output
 *   gamma_q [D]             fp16   q_norm weight, ZERO-CENTRED (Gemma deviation): scale is
 *                                  (1 + gamma), as stored by the model. This is the deliberate
 *                                  difference from the 300IDUO operator, which takes the plain
 *                                  multiplier; add 1 before the op is not equivalent, because
 *                                  the deviation is fp16 and the +1 would be rounded with it.
 *   gamma_k [D]             fp16   k_norm weight, zero-centred
 *   cos     [M..., ROT/2]   fp16   rotary cos half table (NeoX rotate-half half form)
 *   sin     [M..., ROT/2]   fp16   rotary sin half table
 *   q_out   [M..., Hq*D]    fp16   mirrors q (same shape)
 *   k_out   [M..., Hkv*D]   fp16   mirrors k
 *   epsilon attr, OPTIONAL float, default 1e-6
 *
 * D comes from len(gamma_q); Hq/Hkv from the q/k tail dim over D; M... is any leading shape
 * (flattened to tokens). Per row: ms = mean(x^2); xn = x * (1+gamma) * rsqrt(ms+eps); NeoX
 * rotate-half on the first ROT dims; one fp16 rounding at the very end. Tiling rejects
 * (GRAPH_FAILED) any shape that breaks the kernel's alignment assumptions: D % 64 (one vcadd
 * repeat per row half), ROT % 32 and 32 <= ROT <= D (a 32 B aligned half-table row), gamma and
 * table numel contracts, fp16 everywhere.
 */

#include "register/op_def_registry.h"

namespace ops {
class FusedQKNormRopeBSH : public OpDef {
 public:
  explicit FusedQKNormRopeBSH(const char *name) : OpDef(name) {
    this->Input("q")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Input("k")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Input("gamma_q")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Input("gamma_k")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Input("cos")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Input("sin")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();

    this->Output("q_out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("k_out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();

    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);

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
OP_ADD(FusedQKNormRopeBSH);  // register operator info library
}  // namespace ops
