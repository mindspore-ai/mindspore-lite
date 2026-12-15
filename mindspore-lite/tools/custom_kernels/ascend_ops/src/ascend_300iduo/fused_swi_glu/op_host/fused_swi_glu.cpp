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
 * \file fused_swi_glu.cpp
 * \brief OpDef registration for FusedSwiGlu (Atlas 300I Duo LLM FFN).
 */

#include "register/op_def_registry.h"

namespace ops {
// FusedSwiGlu: fused FFN activation y = silu(gate) * up for Atlas 300I Duo
// (dav_m200), fp16 in/out, ND layout (pure-vector AICore kernel).
//
// Replaces the unfused per-layer chain
//   Cast(gate fp16->fp32) + Silu(fp32) + Cast(fp32->fp16) + Mul(up)
// (four kernels, 26 B/elem of GM traffic, four launch hand-offs) with one
// kernel that reads gate/up once, evaluates the whole sigmoid product in
// fp32 inside UB and writes y once (6 B/elem of GM traffic).
//
// Inputs (leading dims are flattened into m by tiling; N is the last dim):
//   gate float16 [M..., N] ND  gate branch (silu acts on this branch)
//   up   float16 [M..., N] ND  up branch, same shape as gate
// Output:
//   y    float16 [M..., N] ND  silu(gate) * up
//
// Formula (silu = g * sigmoid(g) = g / (1 + exp(-g)); gate is the FIRST
// branch, matching the CANN built-in SwiGlu / te_swiglu branch roles and the
// sibling FusedSwiGLUActQuantNZ):
//   y[m, j] = (gate[m, j] / (1 + exp(-gate[m, j]))) * up[m, j]
//
// Numerics: one fp32 division + one fp32 Exp; every intermediate is fp32 and
// the only fp16 rounding is the output cast (the unfused chain also computes
// SiLU in fp32, so the fused op reproduces the chain's arithmetic). Device
// probe 2026-11-22: exp(-g) behaves as a plain fp32 exp here (f32 underflow
// -> 0, sigmoid -> 1.0 for large positive gate), so the reference is the exact
// fp32 formula -- see the README 3.3/4.2.
//
// ND-only registration: CANN 8.5.0 opbuild accepts exactly one format per
// port (a Format list breaks both the aclnn autogen and the kernel opbuild).
// The kernel walks gate/up/y as one flat elementwise stream, so ND storage
// needs no per-row addressing at all.
class FusedSwiGlu : public OpDef {
 public:
  explicit FusedSwiGlu(const char *opName) : OpDef(opName) {
    auto &inGate = this->Input("gate");
    inGate.ParamType(REQUIRED);
    inGate.DataType({ge::DT_FLOAT16});
    inGate.Format({ge::FORMAT_ND});
    inGate.UnknownShapeFormat({ge::FORMAT_ND});
    inGate.AutoContiguous();

    auto &inUp = this->Input("up");
    inUp.ParamType(REQUIRED);
    inUp.DataType({ge::DT_FLOAT16});
    inUp.Format({ge::FORMAT_ND});
    inUp.UnknownShapeFormat({ge::FORMAT_ND});
    inUp.AutoContiguous();

    auto &outY = this->Output("y");
    outY.ParamType(REQUIRED);
    outY.DataType({ge::DT_FLOAT16});
    outY.Format({ge::FORMAT_ND});
    outY.UnknownShapeFormat({ge::FORMAT_ND});
    outY.AutoContiguous();

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true);
    aicConfig.DynamicShapeSupportFlag(true);
    aicConfig.NeedCheckSupportFlag(false);
    aicConfig.DynamicFormatFlag(true);
    // The kernel only needs the flattened element count, so any rank works
    // (same contract as the sibling FusedGeluTanhNZ flat walk).
    aicConfig.DynamicRankSupportFlag(true);
    aicConfig.ExtendCfgInfo("softsync.flag", "true");

    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};

OP_ADD(FusedSwiGlu);
}  // namespace ops
