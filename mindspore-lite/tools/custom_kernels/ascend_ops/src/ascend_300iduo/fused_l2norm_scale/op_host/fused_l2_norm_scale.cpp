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
 * \file fused_l2norm_scale.cpp
 * \brief OpDef registration for FusedL2NormScale (Atlas 300I Duo).
 */

#include "register/op_def_registry.h"

namespace ops {
// FusedL2NormScale: per-row (last-dim) L2 normalisation with an output scale,
// for the Qwen3.5 GDN linear-attention q/k normalisation on Atlas 300I Duo.
// Pure-vector kernel (AICore task, vector pipe only, no Cube).
//
// The deployment chain is Square -> ReduceSum -> Rsqrt -> Mul -> Mul (plus the
// epsilon add), i.e. 5-6 device kernels and 5-6 full passes over x/y. This op
// collapses it into ONE kernel with a single read and a single write of the
// tensor, and does the whole reduction in fp32 inside the core (the fp16 ->
// fp32 promotion of the sum path lives in-kernel; no separate attribute is
// needed, and there is no fp16 square that could overflow for large inputs).
//
// Semantics (per row t,h over the last dim):
//   s[t,h]   = sum_d x[t,h,d]^2
//   y[t,h,:] = x[t,h,:] * (scale / sqrt(s[t,h] + eps))
//
// Inputs / outputs (all ND, fp16):
//   x  float16 [T, H, D]  (any rank >= 2; the last dim is the reduce axis)
//   y  float16 [T, H, D]  same shape as x
// Attributes:
//   eps    float, optional, default 1e-6  (added to the sum of squares)
//   scale  float, optional, default 1.0   (Qwen3.5 passes 1/sqrt(128))
//
// D is not hard-coded to 128: the tiling accepts any multiple of 64 (the
// reduction tree steps 64 fp32 lanes at a time) up to the UB-budget limit; the
// Qwen3.5 GDN site uses D = 128 with H in {8, 16}.
//
// ND-only registration: the reduce axis is the storage-contiguous last dim, so
// an NZ input would scatter every row across 16-row fractals and need a
// gather; the deployment site emits ND (same choice as
// FusedAddRmsNormSmoothQuant, whose NZ variant measured net-negative).
class FusedL2NormScale : public OpDef {
 public:
  explicit FusedL2NormScale(const char *name) : OpDef(name) {
    auto &inX = this->Input("x");
    inX.ParamType(REQUIRED);
    inX.DataType({ge::DT_FLOAT16});
    inX.Format({ge::FORMAT_ND});
    inX.UnknownShapeFormat({ge::FORMAT_ND});
    // The kernel walks rows as contiguous [d] streams; a non-contiguous view
    // must be materialised by the framework instead of silently misread.
    inX.AutoContiguous();

    auto &outY = this->Output("y");
    outY.ParamType(REQUIRED);
    outY.DataType({ge::DT_FLOAT16});
    outY.Format({ge::FORMAT_ND});
    outY.UnknownShapeFormat({ge::FORMAT_ND});
    outY.AutoContiguous();

    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6f);
    this->Attr("scale").AttrType(OPTIONAL).Float(1.0f);

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true);
    aicConfig.DynamicShapeSupportFlag(true);
    aicConfig.NeedCheckSupportFlag(false);
    aicConfig.DynamicFormatFlag(true);
    aicConfig.DynamicRankSupportFlag(false);
    aicConfig.ExtendCfgInfo("softsync.flag", "true");

    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};

OP_ADD(FusedL2NormScale);
}  // namespace ops
