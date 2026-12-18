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
 * \file fused_qsa_sparse_attention_tiling_data.h
 * \brief Host/device tiling-data contract for FusedQsaSparseAttention
 *        (ascend910b, KERNEL_TYPE_MIX_AIC_1_2).
 *
 * The struct is wrapped in namespace fused_qsa_sparse_attention_tiling_detail
 * and is always referenced by its qualified name; no using-declaration imports
 * it into the global namespace.  REGISTER_TILING_DEFAULT / GET_TILING_DATA
 * expanded inside the device-kernel entry accept the qualified type (same
 * convention as fused_qk_l2norm_chunk_gated_delta_rule_tiling_data.h).
 */

#ifndef FUSED_QSA_SPARSE_ATTENTION_TILING_DATA_H
#define FUSED_QSA_SPARSE_ATTENTION_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace qsa_sparse_attention {
// Compile-time geometry (mirrored by host-side checks in the tiling func).
// One task = ROWS query rows of one batch element.  The KV range of a task is
// the contiguous token prefix [0, 64*(taskIdx+1)) -- the per-row selections are
// contained in it (verified on real dumps: union == prefix, no holes).  A lane
// is one 64-token KV tile, i.e. 16 consecutive 4-token groups; a lane value is
// the 16-bit OR of 2^(g mod 16) over the row's selected groups in the lane.
constexpr int64_t HEAD_DIM = 256;  // head_dim fixed by the model
constexpr int64_t TOPK = 512;      // indexer token_budget // 4-token group
constexpr int64_t ROWS = 64;       // query rows per task
constexpr int64_t MAX_KV = 16384;
constexpr int64_t MAX_GROUPS = 64;  // upper bound on ng = hq / hkv
constexpr int64_t MAX_HKV = 8;
constexpr int64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;  // KFC floor
}  // namespace qsa_sparse_attention

namespace fused_qsa_sparse_attention_tiling_detail {
constexpr uint64_t kTilingDataAlign = 8;
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) FusedQsaSparseAttentionTilingData {
  int64_t bSize{0};
  int64_t tqSize{0};
  int64_t kvSize{0};
  int64_t hqSize{0};
  int64_t hkvSize{0};
  int64_t numGroups{0};                     // hq / hkv
  int64_t totalTasks{0};                    // b * ceil(tq / ROWS) 64-row tasks
  AscendC::tiling::TCubeTiling bmm1Tiling;  // [ng*ROWS, kv, HEAD_DIM]  bf16->fp32, transB
  AscendC::tiling::TCubeTiling bmm2Tiling;  // [ng*ROWS, HEAD_DIM, kv]  bf16->fp32
};
#pragma pack(pop)
}  // namespace fused_qsa_sparse_attention_tiling_detail

#endif  // FUSED_QSA_SPARSE_ATTENTION_TILING_DATA_H
