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
 * \file inner_quant_batch_matmul_v3_fp32.cpp
 * \brief OpDef registration for InnerQuantBatchMatmulV3Fp32 (fp32 y)
 * (Atlas 300I Duo W8A8 LLM graphs).
 */

#include "register/op_def_registry.h"

namespace ops {
// InnerQuantBatchMatmulV3Fp32: W8A8 quantized GEMM with per-token output
// dequant (fp32 y) for Atlas 300I Duo (Ascend310P3) LLM graphs, drop-in for
// the CANN built-in QuantBatchMatmulV3 NZ_NZ int8 combo.
//
// Why this op exists:
// the built-in 310P registration matrix has NO NZ_NZ combo on CANN 8.5
// (the 4 registered combos all take x1 ND; the NZ-native producer chain
// SwiGLu-act-quant -> GEMM needs two TransData hops per site), and on
// 9.2 the NZ_NZ combo dispatches the arch20 raw-CCE kernel whose host
// tiling underfills L1 for int8 (k0 = 131072/(m0+n0) elements, i.e. it
// budgets A-ping and B-ping as one shared pool, while the kernel
// allocates four separate 131072-element L1 buffers -- per-buffer budget
// is 131072/max(m0,n0)). This op vendors that exact kernel (bit-identical
// math) with a shape-specialized tiling that doubles k0 for the
// suffix_1536 W8A8 shapes (k-part round trips halved).
//
// Contract (mirrors CANN 9.2 combo 5 exactly; validated in tiling):
//   x1 int8 FRACTAL_NZ [.., M, K]  REQUIRED  activations, transpose_x1=false
//   x2 int8 FRACTAL_NZ [.., N, K]  REQUIRED  W8 weights,   transpose_x2=true
//   scale      float  ND [N]       REQUIRED  per-channel weight dequant
//   offset     float  ND [N]       OPTIONAL  accepted, ignored (the
//                                built-in per-token path ignores it too;
//                                when offset is present the built-in also
//                                drops bias -- mirrored here)
//   bias       int32 ND [N]        OPTIONAL  int32 bias is added in the
//                                int32 L0C domain (exact beyond fp24)
//                                the built-in also accepts float bias,
//                                but this def admits int32 only -- the
//                                W8A8 deployment recipes
//                                (ascend-style quant bias) are int32 anyway
//   pertoken_scale float ND [M]    OPTIONAL  per-row activation dequant;
//                                when present the offset term is dropped
//                                (aclnnQuantMatmulWeightNz formula set)
//   y          fp32 FRACTAL_NZ [.., M, N] REQUIRED (quant_dtype=0, tiling
//                                cross-checks quant_dtype against y)
//
// out = cast_to_y_dtype((acc_i32 [+ bias_i32])_f32 * scale[n] * pertoken_scale[m])
//
// Every port supports exactly one storage format (NZ for the matmul
// operands, ND for the scale/bias vectors), so the deployment chain
// FusedSwiGLuActQuantNZ -> InnerQuantBatchMatmulV3Fp32 connects with zero
// TransData; ND producers connect through a GE-inserted TransData.
//
// Why a dedicated op with one dtype combination:
// GE's dtype selection cannot be steered by an attr: both the converter
// default and the GE session options run in forced-fp16 mode
// (op_dtype_selection_strategy_force_fp16), which rewrites every port of the
// node to DT_FLOAT16 before tiling whenever the op advertises an fp16
// combination at all. A dual-combination def therefore always selects fp16
// and quant_dtype=0 aborts the tiling cross-check (fp16-first and fp32-first
// declarations behave identically). Registering one combination per op keeps
// the fp32 output reachable: the graph emitter picks the Custom node type
// (InnerQuantBatchMatmulV3Fp32) from the desired output dtype, and the
// quant_dtype attr stays the in-graph contract the tiling validates.
namespace {

void InitQuantMatmulPorts(OpDef &def, ge::DataType yDtype) {
  // One dtype/format combination per port: the CANN op build zips the lists
  // positionally (ascendc_bin_param_build.py indexes every tensor's list at
  // combination i), so all ports must declare the same number of combinations.
  auto &inX1 = def.Input("x1");
  inX1.ParamType(REQUIRED);
  inX1.DataType({ge::DT_INT8});
  inX1.Format({ge::FORMAT_FRACTAL_NZ});
  inX1.UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});

  auto &inX2 = def.Input("x2");
  inX2.ParamType(REQUIRED);
  inX2.DataType({ge::DT_INT8});
  inX2.Format({ge::FORMAT_FRACTAL_NZ});
  inX2.UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});

  auto &inScale = def.Input("scale");
  inScale.ParamType(REQUIRED);
  inScale.DataType({ge::DT_FLOAT});
  inScale.Format({ge::FORMAT_ND});
  inScale.UnknownShapeFormat({ge::FORMAT_ND});

  // offset/bias/pertoken_scale stay OPTIONAL. The mslite ONNX-Custom parser
  // (onnx_custom_parser.cc) only marks a node input Optional when the ONNX
  // Custom node carries optional_input_names=[...] listing it (see
  // verify_iqbmm/run_verify.py); the emitter must set that attribute. Do not
  // bump these to REQUIRED to paper over a missing optional_input_names -- that
  // would force every graph to supply offset/bias and break the bias-only
  // variant.
  auto &inOffset = def.Input("offset");
  inOffset.ParamType(OPTIONAL);
  inOffset.DataType({ge::DT_FLOAT});
  inOffset.Format({ge::FORMAT_ND});
  inOffset.UnknownShapeFormat({ge::FORMAT_ND});

  auto &inBias = def.Input("bias");
  inBias.ParamType(OPTIONAL);
  inBias.DataType({ge::DT_INT32});
  inBias.Format({ge::FORMAT_ND});
  inBias.UnknownShapeFormat({ge::FORMAT_ND});

  auto &inPertokenScale = def.Input("pertoken_scale");
  inPertokenScale.ParamType(OPTIONAL);
  inPertokenScale.DataType({ge::DT_FLOAT});
  inPertokenScale.Format({ge::FORMAT_ND});
  inPertokenScale.UnknownShapeFormat({ge::FORMAT_ND});

  auto &outY = def.Output("y");
  outY.ParamType(REQUIRED);
  outY.DataType({yDtype});
  outY.Format({ge::FORMAT_FRACTAL_NZ});
  outY.UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
  outY.AutoContiguous();
}

// Attrs and the 310P AICore config shared by both variants. opFile selects
// the kernel entry (and source basename) the op build compiles for this op.
void InitQuantMatmulAttrs(OpDef &def, const char *opFile) {
  // Attrs mirror the built-in's contract, with two deliberate deviations:
  //  1. bias is int32-only (see the contract note above): fp32 bias is a
  //     built-in-only luxury with no W8A8 deployment use here.
  //  2. the built-in's "dtype" attr is renamed quant_dtype (kept renamed:
  //     the tiling reads the attr by declaration index, and the only
  //     emitter, the bench script's Custom node, uses the same name).
  //
  // transpose_x1/transpose_x2 are declared Int (0/1) instead of Bool: INT
  // attrs are the proven-lossless type through the mslite ONNX-Custom ->
  // mindspore schema -> ge NamedAttrs chain (every repo emitter's *_i attr
  // reaches op_host intact), while Bool has no in-repo precedent and the
  // CANN ONNX plugin itself encodes these two attrs as ints (i == 1 ->
  // true). Values validated in tiling: quant_dtype carries y's dtype as a
  // ge::DataType value (0 = fp32, 1 = fp16) and must match the y descriptor;
  // transpose_x1 must be 0, transpose_x2 must be 1, group_size must be 0.
  def.Attr("quant_dtype").AttrType(REQUIRED).Int();
  def.Attr("transpose_x1").AttrType(OPTIONAL).Int(0);
  def.Attr("transpose_x2").AttrType(OPTIONAL).Int(0);
  def.Attr("group_size").AttrType(OPTIONAL).Int(0);

  OpAICoreConfig aicConfig;
  aicConfig.DynamicCompileStaticFlag(true);
  aicConfig.DynamicShapeSupportFlag(true);
  aicConfig.NeedCheckSupportFlag(false);
  aicConfig.DynamicFormatFlag(true);
  aicConfig.DynamicRankSupportFlag(true);
  aicConfig.ExtendCfgInfo("softsync.flag", "true");
  aicConfig.ExtendCfgInfo("opFile.value", opFile);

  def.AICore().AddConfig("ascend310p", aicConfig);
}
}  // namespace

class InnerQuantBatchMatmulV3Fp32 : public OpDef {
 public:
  explicit InnerQuantBatchMatmulV3Fp32(const char *opName) : OpDef(opName) {
    InitQuantMatmulPorts(*this, ge::DT_FLOAT);
    InitQuantMatmulAttrs(*this, "inner_quant_batch_matmul_v3_fp32");
  }
};

OP_ADD(InnerQuantBatchMatmulV3Fp32);
}  // namespace ops
