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

#ifndef OPT_TILING_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_TILING_H
#define OPT_TILING_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_TILING_H

#include <stdint.h>
#include <stdio.h>

#define OP_LOGW(opName, ...)                           \
  do {                                                 \
    (void)(opName);                                    \
    fprintf(stderr, "[FQKProjNd][WARN] " __VA_ARGS__); \
    fprintf(stderr, "\n");                             \
  } while (0)
#define OP_LOGE(opName, ...)                            \
  do {                                                  \
    (void)(opName);                                     \
    fprintf(stderr, "[FQKProjNd][ERROR] " __VA_ARGS__); \
    fprintf(stderr, "\n");                              \
  } while (0)

// Byte-identical to op_kernel/fused_qk_proj_norm_rope_nd_split_tiling_data.h.
namespace tiling_detail {
#pragma pack(push, 8)
struct FusedQkProjNormRopeNdSplitTilingData {
  uint32_t coreNum = 0;   // AI Core blocks launched (= min(AIC, Nh))
  uint32_t m = 0;         // rows = sequence length S
  uint32_t k = 0;         // reduction dim K
  uint32_t n = 0;         // columns of q (and of k) = Nh * 128
  uint32_t nh = 0;        // num_heads (n / 128)
  uint32_t mTiles = 0;    // ceil(m / 256)
  uint32_t text_len = 0;  // leading text rows written to the split outputs
  float epsilon = 1e-6f;  // RMSNorm epsilon
  float invD = 0.0f;      // 1 / 128
  uint32_t reserved = 0;
};
#pragma pack(pop)
static_assert(sizeof(FusedQkProjNormRopeNdSplitTilingData) == 40, "tiling struct size");
}  // namespace tiling_detail

#endif  // OPT_TILING_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_TILING_H
