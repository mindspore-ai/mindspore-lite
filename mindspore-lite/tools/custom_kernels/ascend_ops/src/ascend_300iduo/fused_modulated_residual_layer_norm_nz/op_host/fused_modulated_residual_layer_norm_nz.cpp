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
// FusedModulatedResidualLayerNormNz: FusedModulatedResidualLayerNorm with an FRACTAL_NZ y.
//
// Same semantics and fp16 double-rounding contract as
// FusedModulatedResidualLayerNorm (a transformer sub-layer tail):
//   r = x1 + x2Scale * tanh(gate_row) * x2
//   y = LayerNorm(r, epsilon) * (1 + scale_row)          (no gamma/beta)
// but the normalised+modulated output y is written directly in FRACTAL_NZ
// storage so the downstream NZ-input GEMMs (InnerBatchMatMul gate_up and the
// built-in qkv BatchMatMul) consume it without a graph TransData pass. x1/x2
// and the residual output r stay ND.
//
// Inputs:
//   x1    float16 ND [M, N] or [1, M, N]   residual (M % 16 == 0)
//   x2    float16 ND same as x1            sub-layer output (AllReduce payload)
//   gate  float16 ND [2, N]                modulation row 0 / row 1; NOT tanh'ed
//   scale float16 ND [2, N]                modulation row 0 / row 1; NOT 1+
// Outputs:
//   r     float16 ND [1, M, N]             residual sum (next hidden)
//   y     float16 FRACTAL_NZ, logical [1, M, N]  normalised + modulated
// Attributes:
//   epsilon  float, optional, default 1e-5  added to the biased variance
//   split_row int, required                 rows [0, split_row) use row 1
//   x2_scale float, optional, default 1.0   undoes the AllReduce 1/16 pre-scale
class FusedModulatedResidualLayerNormNz : public OpDef {
 public:
  explicit FusedModulatedResidualLayerNormNz(const char *name) : OpDef(name) {
    this->Input("x1")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("x2")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("gate")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("scale")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("r")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_FRACTAL_NZ})
      .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ})
      .AutoContiguous();

    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);
    this->Attr("split_row").AttrType(REQUIRED).Int();
    this->Attr("x2_scale").AttrType(OPTIONAL).Float(1.0f);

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

// cppcheck-suppress constParameterCallback
OP_ADD(FusedModulatedResidualLayerNormNz);
}  // namespace ops
