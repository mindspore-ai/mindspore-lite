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
// FusedModulatedResidualLayerNorm: the DiT sub-layer tail
//   r = x1 + x2Scale * tanh(gate_row) * x2
//   y = LayerNorm(r, epsilon) * (1 + scale_row)      (no gamma/beta)
// collapsed into ONE pure-vector kernel (Atlas 300I Duo / 310P). The deployed
// chain spends 4.83 ms per call (AutomaticBufferFusionOp 0.848 + TransData
// 0.474 + LayerNorm 2.291 + TransData 0.539 + Mul 0.675) on 5 kernel launches
// and 5 full passes over ~37.7 MB tensors; this op touches every byte once:
// 2 reads (x1, x2) + 2 writes (r, y), and never materialises the [M, N]
// modulation tensors (gate/scale stay [2, N]).
//
// Inputs:
//   x1    float16 [P..., M, N]  FRACTAL_NZ (or ND)  residual
//   x2    float16 [P..., M, N]  same as x1            sub-layer output (already
//                                                     carries the AllReduce 1/16
//                                                     pre-scale; x2Scale=16
//                                                     undoes it)
//   gate  float16 ND [2, N]     row 0 = image, row 1 = text; NOT tanh'ed
//   scale float16 ND [2, N]     same row split; NOT 1+
// Outputs:
//   r     float16 [P..., M, N]  same format as x1   residual sum (next hidden)
//   y     float16 [P..., M, N]  same format as x1   normalised + modulated
// Attributes:
//   epsilon  float, optional, default 1e-5  (added to the biased variance)
//   split_row int,  required                rows [0, split_row) are text (row 1)
//   x2_scale float, optional, default 1.0   actual deployment value 16.0
//
// Format registration: one switch for all four data ports (kIoFormat below).
// Current status (2026-11-28): the operator is registered as ND because an NZ
// output made GE fail to infer the downstream BatchMatMul shape. NZ remains the
// target layout; the tiling resolves the actual storage layout at run time and
// the kernel carries both copy paths. To move to the NZ deployment layout, set
// kIoFormat to ge::FORMAT_FRACTAL_NZ; the tiling and kernel need no change and
// GE inserts/removes the orphan TransData itself.
class FusedModulatedResidualLayerNorm : public OpDef {
 public:
  explicit FusedModulatedResidualLayerNorm(const char *name) : OpDef(name) {
    constexpr auto kIoFormat = ge::FORMAT_ND;

    this->Input("x1")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({kIoFormat})
      .UnknownShapeFormat({kIoFormat});
    this->Input("x2")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({kIoFormat})
      .UnknownShapeFormat({kIoFormat});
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
      .Format({kIoFormat})
      .UnknownShapeFormat({kIoFormat})
      .AutoContiguous();
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({kIoFormat})
      .UnknownShapeFormat({kIoFormat})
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

OP_ADD(FusedModulatedResidualLayerNorm);
}  // namespace ops
