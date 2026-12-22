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
// FusedQkProjNormRopeNdSplit: fused Q/K projection (Cube GEMM) + per-head RMSNorm +
// GPT-J RoPE (vector epilogue) for a transformer attention block, fp16 only.
//
// Inputs:
//   x1       float16 FRACTAL_NZ [1, S, K]  (GE inserts TransData after ND producer)
//   wq       float16 FRACTAL_NZ [K, N]     q projection weight (N = Nh * 128)
//   wk       float16 FRACTAL_NZ [K, N]     k projection weight
//   gamma_q  float16 [128]      q RMSNorm weight
//   gamma_k  float16 [128]      k RMSNorm weight
//   cos      float16 [S, 64]
//   sin      float16 [S, 64]
// Outputs:
//   q        float16 [1, S, N]  RoPE-rotated, [real64 | imag64] per head
//   k        float16 [1, S, N]
// Attributes (optional):
//   num_heads  int   (0 = derive N / 128)
//   head_dim   int   (0 = derive; must be 128)
//   epsilon    float (1e-6)
class FusedQkProjNormRopeNdSplit : public OpDef {
 public:
  explicit FusedQkProjNormRopeNdSplit(const char *name) : OpDef(name) {
    this->Input("x1")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_FRACTAL_NZ})
      .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
    this->Input("wq")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_FRACTAL_NZ})
      .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
    this->Input("wk")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_FRACTAL_NZ})
      .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
    this->Input("gamma_q")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("gamma_k")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("cos")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("sin")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("q_img")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("q_txt")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("k")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("k_txt")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();

    this->Attr("num_heads").AttrType(OPTIONAL).Int(0);
    this->Attr("head_dim").AttrType(OPTIONAL).Int(0);
    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);
    this->Attr("text_len").AttrType(OPTIONAL).Int(0);

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      .DynamicFormatFlag(false)
      .DynamicRankSupportFlag(true)
      .ExtendCfgInfo("softsync.flag", "true");
    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};

// cppcheck-suppress constParameterCallback
OP_ADD(FusedQkProjNormRopeNdSplit);
}  // namespace ops
