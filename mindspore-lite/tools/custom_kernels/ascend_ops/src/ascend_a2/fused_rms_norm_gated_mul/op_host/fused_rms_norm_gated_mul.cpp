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

/* fused_rms_norm_gated_mul.cpp Op prototype for FusedRmsNormGatedMul (A2). */

#include "register/op_def_registry.h"

namespace ops {
class FusedRmsNormGatedMul : public OpDef {
 public:
  explicit FusedRmsNormGatedMul(const char *name) : OpDef(name) {
    // Fused Gated-DeltaNet gated RMSNorm: y = rms_norm(x, w) * silu(gate), see the kernel file
    // for the two fp16 rounding points this reproduces. Inputs are ND fp16 only (the deployment
    // dtype); tiling rejects anything else.
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

    this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).AutoContiguous();

    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false);

    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(FusedRmsNormGatedMul);
}  // namespace ops
