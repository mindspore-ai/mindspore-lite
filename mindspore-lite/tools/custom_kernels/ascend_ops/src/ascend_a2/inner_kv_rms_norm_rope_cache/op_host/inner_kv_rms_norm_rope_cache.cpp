/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file inner_kv_rms_norm_rope_cache_def.cpp
 * @brief Op definition: fused decode KV prelude.
 *
 *   inputs:  qkv (bf16, any rank, k block at tail-2HD), gamma (bf16 [D],
 *            raw RMSNorm scale weight), cos/sin (bf16, numel D, duplicated halves),
 *            index (int32/int64, numel 1, write position), k_cache/v_cache
 *            (bf16 [1, H, L, D])
 *   outputs: k_cache_out / v_cache_out (bf16, same shape as caches)
 *   attr:    epsilon (float, default 1e-6)
 *
 * `index` is declared with DataTypeList (int32/int64) + FormatList(ND, ND) —
 * the SAME multi-dtype pattern as chunk_gated_delta_rule (which deliberately
 * uses duplicate ND formats; opbuild accepts it and GE merely logs
 * op_def_impl.cc:906 "Element of FormatList must be unique!" as noise).
 *
 * Empirical dtype facts on this mslite+CANN9.2 pipeline (probed via a single-
 * dtype int64-only build whose conversion FAILED with "data type DT_INT32 of
 * input [index] is not supported. All supported ... is Data Type: {DT_INT64}"):
 *   - position_ids is an ONNX graph input declared int64; the mslite->GE
 *     pipeline DOWNGRADES int64 GRAPH INPUTS to DT_INT32. An inserted ONNX
 *     Cast(position_ids -> int64) feeding the Custom node input[4] does NOT
 *     survive import: GE still sees DT_INT32 at the Custom node. So the def
 *     MUST accept int32; int64 is kept for robustness/graph-consistency.
 *   - The kernel + tiling are dtype-agnostic: tiling probes the descriptor and
 *     sets tilingData_.indexIsInt32 (1 = 4-byte, 0 = 8-byte read), so either
 *     runtime dtype is handled correctly.
 * NO UnknownShapeFormat is declared on ANY input/output: with any multi-
 * dtype list the converter's InitUnknownFormatAndDtype would see a size
 * mismatch ("Inconsistent format size [1] and data type size [2]", EZ3003).
 * Omitting it makes the converter fall back to the format list (same pattern
 * as chunk_gated_delta_rule / built-in DynamicRNNV2 on 910b).
 */

#include "register/op_def_registry.h"

namespace ops {
class InnerKvRmsNormRopeCache : public OpDef {
 public:
  explicit InnerKvRmsNormRopeCache(const char *name) : OpDef(name) {
    this->Input("qkv").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("gamma").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("cos").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("sin").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("index")
      .ParamType(REQUIRED)
      .DataTypeList({ge::DT_INT32, ge::DT_INT64})
      .FormatList({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("k_cache").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("v_cache").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Output("k_cache_out").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Output("v_cache_out").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Attr("epsilon").Float(1e-6f);
    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false);
    this->AICore().AddConfig("ascend910b", aicConfig);
  }
};
OP_ADD(InnerKvRmsNormRopeCache);
}  // namespace ops
