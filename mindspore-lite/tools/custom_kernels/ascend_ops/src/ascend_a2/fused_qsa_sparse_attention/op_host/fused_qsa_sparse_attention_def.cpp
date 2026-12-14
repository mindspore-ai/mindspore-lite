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
 * \file fused_qsa_sparse_attention_def.cpp
 * \brief Op prototype for FusedQsaSparseAttention — Cube+AIV mixed sparse
 *        attention for the Qwen4-35B-A3B lite_boost adapter (P2b).
 *
 * Replaces the eager chain
 *   build_topk_attention_mask (int8 scatter, ~5.5 ms/layer)
 *   + _sparse_attention (GQA expand + bf16 matmul chain, ~4.7 ms/layer)
 *   + GQA materialization (~0.3 ms/layer)
 * with one fused kernel driven by the indexer's per-row group selections.
 *
 * Interface (all layouts ND):
 *   query        BF16  [B, Tq, Hq, 256]      BSHD projection layout
 *   key          BF16  [B, Hkv, kv, 256]     head-major (kv rows contiguous
 *                                            per head; free view when Hkv==1)
 *   value        BF16  [B, Hkv, kv, 256]
 *   topk_groups  INT32 [B, Tq, 512]          group ids (4 tokens/group), -1
 *                                            sentinel, unsorted, per row,
 *                                            shared across heads
 *   out          BF16  [B, Tq, Hq, 256]
 *
 * Semantics: visible(r, t) = (t <= r) AND (group_bit(r, t/4) OR
 * (t/4 == r/4 AND (r % 4) != 3)) — the exact expansion of
 * build_topk_attention_mask(_expand_selected_groups) including the tail.
 * Softmax scaling 1/sqrt(256) = 0.0625 is a compile-time constant.
 */

#include "register/op_def_registry.h"

namespace ops {
class FusedQsaSparseAttention : public OpDef {
 public:
  explicit FusedQsaSparseAttention(const char *name) : OpDef(name) {
    // The kernel addresses every input by contiguous offsets, so the framework
    // must insert a contiguous copy for any non-contiguous view.
    this->Input("query").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    this->Input("key").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    this->Input("value").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    this->Input("topk_groups").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();

    this->Output("out").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();

    OpAICoreConfig aicoreConfig;
    // The op only accepts the fully static 4-D contract enforced by InferShape
    // (rank and every dim known) and the tiling (shape relations), so it does
    // not advertise dynamic rank/shape support.
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(false)
      .DynamicShapeSupportFlag(false)
      .NeedCheckSupportFlag(false)
      .ExtendCfgInfo("softsync.flag", "true");
    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(FusedQsaSparseAttention);
}  // namespace ops
