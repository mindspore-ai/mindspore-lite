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
 * \file fused_add_rms_norm_mixed.cpp
 * \brief OpDef registration for FusedAddRmsNormMixed (Atlas 300I Duo).
 */

#include "register/op_def_registry.h"

namespace ops {
// FusedAddRmsNormMixed: residual add + RMSNorm with a MIXED-precision residual
// stream, for the LLM pre/post-attention norm chain on Atlas 300I Duo.
//
// The deployment chain is
//     Cast(x fp16 -> fp32) -> InplaceAddRmsNorm(fp32) -> Cast(y fp32 -> fp16)
// i.e. two fp32 activation tensors are streamed through a fp32 add+norm and the
// fp16 activation is expanded to fp32 twice per layer. This op keeps the
// residual stream in fp32 (the accumulation must not be rounded, otherwise the
// 28-layer residual drifts) but consumes the fp16 activation directly and emits
// the normalised hidden state in fp16, so the two Casts disappear and the
// per-layer traffic drops from ~30B/element to ~12B/element.
//
// Semantics (per row over the last dim; gamma and the stats are fp32):
//   r        = residual + fp32(x)
//   sumsq    = sum_d r[d]^2
//   y[d]     = fp16(r[d] * rsqrt(sumsq / d + eps) * gamma[d])
//   residual_out = r
//
// Inputs / outputs (ND):
//   x             float16 [M..., D]
//   residual      float32 [M..., D]   same shape as x
//   gamma         float32 [D]
//   y             float16 [M..., D]   same shape as x (single fp16 rounding)
//   residual_out  float32 [M..., D]   same shape as x
// Attributes:
//   epsilon  float, optional, default 1e-6
//
// Numerics: the fp16 x is promoted exactly to fp32; the add, the sum of
// squares and the normalisation are fp32; only the output y is rounded once.
// D must be a multiple of 64 (fp32 reduce lanes) and no larger than 2048
// (the kernel's 8 KB fp32 gamma staging buffer); 1024 in the deployment.
//
// ND-only registration: the reduce axis is the storage-contiguous last dim;
// the deployment site emits ND (the producers are the fp16 matmul / PFA
// outputs, the residual is the fp32 stream).
class FusedAddRmsNormMixed : public OpDef {
 public:
  explicit FusedAddRmsNormMixed(const char *name) : OpDef(name) {
    auto &inX = this->Input("x");
    inX.ParamType(REQUIRED);
    inX.DataType({ge::DT_FLOAT16});
    inX.Format({ge::FORMAT_ND});
    inX.UnknownShapeFormat({ge::FORMAT_ND});
    inX.AutoContiguous();

    auto &inResidual = this->Input("residual");
    inResidual.ParamType(REQUIRED);
    inResidual.DataType({ge::DT_FLOAT});
    inResidual.Format({ge::FORMAT_ND});
    inResidual.UnknownShapeFormat({ge::FORMAT_ND});
    inResidual.AutoContiguous();

    auto &inGamma = this->Input("gamma");
    inGamma.ParamType(REQUIRED);
    inGamma.DataType({ge::DT_FLOAT});
    inGamma.Format({ge::FORMAT_ND});
    inGamma.UnknownShapeFormat({ge::FORMAT_ND});
    inGamma.AutoContiguous();

    auto &outY = this->Output("y");
    outY.ParamType(REQUIRED);
    outY.DataType({ge::DT_FLOAT16});
    outY.Format({ge::FORMAT_ND});
    outY.UnknownShapeFormat({ge::FORMAT_ND});
    outY.AutoContiguous();

    auto &outResidual = this->Output("residual_out");
    outResidual.ParamType(REQUIRED);
    outResidual.DataType({ge::DT_FLOAT});
    outResidual.Format({ge::FORMAT_ND});
    outResidual.UnknownShapeFormat({ge::FORMAT_ND});
    outResidual.AutoContiguous();

    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);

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

OP_ADD(FusedAddRmsNormMixed);
}  // namespace ops
