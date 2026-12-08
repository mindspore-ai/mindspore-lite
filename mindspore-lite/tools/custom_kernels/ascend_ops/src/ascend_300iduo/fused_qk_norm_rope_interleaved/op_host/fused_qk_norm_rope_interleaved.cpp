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

#include "register/op_def_registry.h"

namespace ops {
// FusedQKNormRopeInterleaved: per-head RMSNorm (qk_norm) + GPT-J *interleaved*
// RoPE, fp32 statistics, single fp16 rounding at the output, plus the
// BSH -> BNSD transpose on the write path. Atlas 300I Duo (dav_m200), pure
// vector kernel (AICore task). New operator; does NOT touch the sibling
// FusedQKNormRopeBSH (NeoX rotate-half, BSH out).
//
// Replaces, per DiT layer, the q (and k) chain:
//     q  = rms_norm(x, gamma, eps)          # over the last head_dim=128
//     q  = rope_interleaved(q)              # GPT-J pair (2i, 2i+1)
//     qb = q.transpose(1, 2).to(fp16)       # [B,S,Nh,D] -> [B,Nh,S,D]
//
// Interleaved RoPE (A = D/2 = 64; cos/sin are the FULL [S, A] table):
//     for i in [0, A):
//         y[2i]   = u[2i]  *cos[pos,i] - u[2i+1]*sin[pos,i]
//         y[2i+1] = u[2i]  *sin[pos,i] + u[2i+1]*cos[pos,i]
//
// Inputs (ND, row-major). x may be float32 or float16; gamma/cos/sin follow
// x's dtype; the output is always float16.
//   x      [B, S, H]            H = Nh*D, head-major within the row
//   gamma  [D]                  qk_norm per-channel weight (broadcast over heads)
//   cos    [S, A]               interleaved cos, A = D/2
//   sin    [S, A]               interleaved sin, A = D/2
// Output (ND, row-major):
//   y      [B, Nh, S, D]        float16, BNSD (directly consumable by InnerPFA)
//
// Attributes (advisory -- see GRAPH_INTEGRATION.md):
//   num_heads    int    (optional, 0)  Nh; 0 = derive from H/head_dim
//   head_dim     int    (optional, 0)  D (must be 128); 0 = derive from gamma [D]
//   epsilon      float  (optional)     RMSNorm epsilon (block.norm_q.eps), 1e-6
//   interleaved  int    (optional)     must be 1 (placeholder for future RoPE modes)
//
// These are OPTIONAL on purpose. The Qwen-Image export writes
// head_dim/epsilon/interleaved but NOT num_heads, and the GE graph path rejects
// such a node twice over: (1) a custom node missing any OpDef-required attribute
// gets an EMPTY RuntimeAttrs vector ("the index 0 out of range 0" in infershape),
// and (2) engine placement refuses a node that lacks a "required" attribute
// listed in the op information library (EZ3002 "attribute[num_heads] ... is not
// found"). With both attributes optional, infershape/tiling derive D from
// gamma's shape and Nh = H/D (0 means "derive"), and a value > 0 is only used as
// a cross-check. The deployed epsilon is 1e-6, which is also the default.
//
// Numerics: squares / row-sum / rsqrt / normalise / RoPE all run in fp32 in UB
// (fp32 statistics red line); the only fp16 rounding is the final output cast
// (better than the decomposed chain, which rounds x*invRms in fp16).
class FusedQKNormRopeInterleaved : public OpDef {
 public:
  explicit FusedQKNormRopeInterleaved(const char *name) : OpDef(name) {
    // Two dtype combos, index 0 first: {fp16} (the deployed DiT graph) and
    // {fp32} (the kernel's fp32-statistics path, exercised by the aclnn case
    // matrix).  The fp32 combo was dropped on 2026-11-28 as a suspect for the
    // GE graph failure; that was a false lead (the real cause was the missing
    // num_heads attribute -- see GRAPH_INTEGRATION.md), and dropping it left
    // the documented fp32 input contract unreachable through aclnn (the
    // DT_FLOAT cases fail with EZ1001 "io input dtype ... not supported").
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("gamma")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("cos")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("sin")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();
    // 0 = "derive from the input shapes" (see the attribute notes above): the
    // GE graph path must accept a node that does not carry them.
    this->Attr("num_heads").AttrType(OPTIONAL).Int(0);
    this->Attr("head_dim").AttrType(OPTIONAL).Int(0);
    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);
    this->Attr("interleaved").AttrType(OPTIONAL).Int(1);

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .ExtendCfgInfo("softsync.flag", "true");
    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};

OP_ADD(FusedQKNormRopeInterleaved);
}  // namespace ops
