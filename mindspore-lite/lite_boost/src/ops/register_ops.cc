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

#include <torch/library.h>
#include "plugin/rain_fusion_attention.h"
#include "plugin/recurrent_gated_delta_rule.h"
#include "plugin/chunk_gated_delta_rule.h"
#include "plugin/fused_qk_l2norm_chunk_gated_delta_rule.h"
#include "plugin/fused_causal_conv_silu.h"
#include "plugin/quant_matmul_w4a8.h"
#include "plugin/qkv_rms_norm_rope_cache.h"

// RainFusionAttention
TORCH_LIBRARY(lite_boost, m) {
  m.def(R"str(
    rain_fusion_attention(
      Tensor query,
      Tensor key,
      Tensor value,
      Tensor select_idx,
      Tensor select_num_idx,
      int[] block_shape,
      Tensor? attn_mask=None,
      int[]? actual_seq_lengths=None,
      int[]? actual_seq_lengths_kv=None,
      Tensor? block_table=None,
      str q_input_layout="TND",
      str kv_input_layout="TND",
      int num_key_value_heads=1,
      int mask_type=0,
      float scale_value=1.0,
      int inner_precise=1,
      int block_size=0
    ) -> (Tensor, Tensor)
  )str");

  // RecurrentGatedDeltaRule
  m.def(R"str(
    recurrent_gated_delta_rule(
      Tensor query,
      Tensor key,
      Tensor value,
      Tensor beta,
      Tensor state,
      Tensor actual_seq_lengths,
      Tensor ssm_state_indices,
      Tensor g,
      Tensor gk,
      Tensor num_accepted_tokens,
      float scale_value=1.0
    ) -> (Tensor, Tensor)
  )str");

  // InnerChunkGatedDeltaRule (prefill / chunk-level) — ascend_a2 (ascend910b) op spec.
  // TND layout; bf16 q/k/v/beta/state, float32 g (optional), int32 actual_seq_lengths.
  m.def(R"str(
    chunk_gated_delta_rule(
      Tensor query,
      Tensor key,
      Tensor value,
      Tensor beta,
      Tensor initial_state,
      Tensor actual_seq_lengths,
      Tensor? g=None,
      float scale_value=1.0
    ) -> (Tensor, Tensor)
  )str");

  // FusedQkL2NormChunkGatedDeltaRule — InnerChunkGatedDeltaRule with the host-side q/k row L2
  // normalization fused in (query/key are RAW) and optional in-kernel pad-row zeroing.
  // Same TND layout / dtypes as chunk_gated_delta_rule; ascend_a2 (ascend910b) op spec.
  m.def(R"str(
    fused_qk_l2norm_chunk_gated_delta_rule(
      Tensor query,
      Tensor key,
      Tensor value,
      Tensor beta,
      Tensor initial_state,
      Tensor actual_seq_lengths,
      Tensor? g=None,
      float scale_value=1.0,
      bool out_zero_pad_rows=False
    ) -> (Tensor, Tensor)
  )str");

  // FusedCausalConvSilu: Qwen3.5 gated-DeltaNet short-conv + SiLU, fixed 4 taps.
  // BTS layout: x [B, T, S], weight [K=4, S], bias [S], int32 seq_len [1..8],
  // conv_state_in [B, K, S] carrying the first window's left context (rows 1..K-1); None
  // means a fresh sequence and zero-pads. Returns (y [B, T, S], conv_state [B, K, S]) — the
  // trailing K rows are the recurrent-state cache the decode path consumes.
  m.def(R"str(
    fused_causal_conv_silu(
      Tensor x,
      Tensor weight,
      Tensor bias,
      Tensor seq_len,
      Tensor? conv_state_in=None
    ) -> (Tensor, Tensor)
  )str");

  // QuantMatmulW4a8: INT4×INT8→BF16 matmul
  m.def(R"str(quant_matmul_w4a8(
    Tensor act, Tensor weight, Tensor scale,
    Tensor bias, Tensor x_scale, Tensor output_bias) -> (Tensor))str");

  // QkvRmsNormRopeCache: fused q/k RMSNorm + rotate-half RoPE + paged KV cache
  m.def(R"str(qkv_rms_norm_rope_cache(
    Tensor qkv,
    Tensor q_gamma,
    Tensor k_gamma,
    Tensor cos,
    Tensor sin,
    Tensor index,
    int[] qkv_size,
    int[] head_nums,
    float epsilon=0.000001,
    str cache_mode="PA_NZ"
  ) -> (Tensor, Tensor, Tensor))str");
}

TORCH_LIBRARY_IMPL(lite_boost, PrivateUse1, m) {
  m.impl("rain_fusion_attention", &RainFusionAttentionLiteBoostImplNPU);
  m.impl("recurrent_gated_delta_rule", &RecurrentGatedDeltaRuleLiteBoostImplNPU);
  m.impl("chunk_gated_delta_rule", &lite_boost::InnerChunkGatedDeltaRuleLiteBoostImplNPU);
  m.impl("fused_qk_l2norm_chunk_gated_delta_rule", &lite_boost::FusedQkL2NormChunkGatedDeltaRuleLiteBoostImplNPU);
  m.impl("fused_causal_conv_silu", &lite_boost::FusedCausalConvSiluLiteBoostImplNPU);
  m.impl("quant_matmul_w4a8", &lite_boost::QuantMatmulW4a8LiteBoostImplNPU);
  m.impl("qkv_rms_norm_rope_cache", &lite_boost::QkvRmsNormRopeCacheLiteBoostImplNPU);
}
