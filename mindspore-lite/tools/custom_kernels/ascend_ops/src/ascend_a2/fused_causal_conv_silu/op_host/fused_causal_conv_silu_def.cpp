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

/* fused_causal_conv_silu_def.cpp Op prototype for FusedCausalConvSilu (ascend910b). */

#include "register/op_def_registry.h"

namespace ops {
class FusedCausalConvSilu : public OpDef {
 public:
  explicit FusedCausalConvSilu(const char *name) : OpDef(name) {
    // x/weight/bias/y/conv_state accept BOTH BF16 and FP16 via DataTypeList/FormatList (the
    // multi-dtype API); tiling rejects mixed combinations, so only the all-BF16 and all-FP16
    // kernel binaries are ever selected. A single-dtype `DataType({...})` with a multi-element
    // list trips "Inconsistent format/data type size" — DataTypeList is the correct API (same
    // pattern as ChunkGatedDeltaRule).
    this->Input("x")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_BF16, ge::DT_FLOAT16})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("weight")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_BF16, ge::DT_FLOAT16})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("bias")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_BF16, ge::DT_FLOAT16})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("seq_len").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    // conv_state_in ([B, K, C]) supplies the first window's left context (rows 1..K-1; row 0
    // only feeds the following step's cache). Fresh sequences pass a zeros constant, whose
    // rows reproduce the in-kernel zero pad. It is REQUIRED rather than OPTIONAL because GE's
    // OM build compares the node-recorded input param types against the OpDef exactly and the
    // CANN MindIR adapter stamps every Custom-node input Required — an Optional def input
    // fails that check.
    this->Input("conv_state_in")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_BF16, ge::DT_FLOAT16})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND});

    this->Output("y")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_BF16, ge::DT_FLOAT16})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("conv_state")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_BF16, ge::DT_FLOAT16})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false);

    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(FusedCausalConvSilu);
}  // namespace ops
