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
 * \file inner_matmul_v3.cpp
 * \brief Op prototype for InnerMatmulV3: a dense Cube GEMM, out = x1 * x2^T + bias.
 *
 * Why this exists: CANN ships MatMulV3 with prebuilt kernels, but registers no graph-mode
 * dtype/shape inference for it, so a graph node of that type never survives conversion (the
 * converter's InferShapePass reports "custom infer_datatype func" missing). Running it as a
 * vendor custom op brings the same Cube engine into the graph: the kernel is written against
 * the CANN high-level Matmul API (lib/matmul_intf.h), which is what MatMulV3's own kernels use,
 * and the tile tiling is a stock MatmulApiTiling, so the operand contract is MatMulV3's:
 *
 *   x1    BF16|FP16  (..., M, K) ND   activation; leading dims are a batch of independent
 *                                     GEMMs (F.linear's N-D rule)
 *   x2    BF16|FP16  (N, K)      ND   weight, i.e. nn.Linear.weight's [out, in] layout --
 *                                     MatMulV3's transpose_x2=true case
 *   bias  FP32       (N,)        ND   optional; fed through the Cube's C2 Bias Table
 *   y     BF16|FP16  (..., M, N) ND   x1's leading dims, feature dim replaced by N
 *
 * Only one attribute:
 *   weight_nz  When true, x2 keeps its logical [N, K] shape but holds fractal-NZ-ordered bytes,
 *              matching MatMulV3's FRACTAL_NZ x2 input: the B window is fetched with a plain
 *              fractal copy instead of the DMA's ND->NZ conversion. N and K must be multiples
 *              of 16, since an NZ tensor has no partial fractals.
 *
 * bias is fp32 for both activation dtypes. The Cube's C2 bias table consumes fp32, so keeping
 * the input fp32 removes a cast kernel from the graph; MatMulV3 declares the same combination
 * (bias float with bf16/fp16 x1).
 *
 * The dtype lists carry the two supported combinations -- (bf16, bf16, f32, bf16) and
 * (fp16, fp16, f32, fp16) -- and every tensor's list therefore has the same length, because the
 * CANN op build zips them positionally: ascendc_bin_param_build.py walks combination i by
 * indexing every tensor's dtype list at i, and a mismatch makes it emit a param with no dtype
 * at all (which then trips "DataTypeList can not be empty" downstream). The format lists mirror
 * the dtype lists for the same reason -- the op supports exactly one format, so every entry is
 * ND; the NZ layout of x2 is expressed by the attribute, not by a format list.
 */

#include "register/op_def_registry.h"

namespace ops {
class InnerMatmulV3 : public OpDef {
 public:
  explicit InnerMatmulV3(const char *name) : OpDef(name) {
    this->Input("x1")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16, ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("x2")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16, ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("bias")
      .ParamType(OPTIONAL)
      .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16, ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();

    // Layout of x2's bytes, not of its shape: see the file header.
    this->Attr("weight_nz").AttrType(OPTIONAL).Bool(false);

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      // opFile is set explicitly so the kernel entry file name is pinned to
      // op_kernel/inner_matmul_v3.cpp (the CMake build compiles op_kernel/${opFile}.cpp)
      // instead of relying on CamelCase->snake_case inference.
      .ExtendCfgInfo("opFile.value", "inner_matmul_v3");
    // Atlas 800I A2 (910B) only.
    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
// cppcheck-suppress constParameterCallback ; OP_ADD generates a callback with a framework-fixed signature.
OP_ADD(InnerMatmulV3);  // register operator info library
}  // namespace ops
