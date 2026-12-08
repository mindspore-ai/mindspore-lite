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

#ifndef OP_TILING_FUSED_QK_NORM_ROPE_INTERLEAVED_TILING_H
#define OP_TILING_FUSED_QK_NORM_ROPE_INTERLEAVED_TILING_H

#include <stdint.h>
#include <stdio.h>

// Self-contained host-side (tiling) log macros.  CANN's op_common/log/log.h is
// not on the opbuild include path here (only ${ASCEND_CANN_PACKAGE_PATH}/include
// is), so the op ships the two levels its tiling uses -- the same stub pattern as
// inner_prompt_flash_attention / inner_quant_batch_matmul_v3.
#define OP_LOGW(opName, ...)                          \
  do {                                                \
    (void)(opName);                                   \
    fprintf(stderr, "[FQKNRope][WARN] " __VA_ARGS__); \
    fprintf(stderr, "\n");                            \
  } while (0)
#define OP_LOGE(opName, ...)                           \
  do {                                                 \
    (void)(opName);                                    \
    fprintf(stderr, "[FQKNRope][ERROR] " __VA_ARGS__); \
    fprintf(stderr, "\n");                             \
  } while (0)

// Byte-identical to op_kernel/fused_qk_norm_rope_interleaved_tiling_data.h.
// The type lives in tiling_detail so REGISTER_TILING_DEFAULT can keep its
// namespace-qualified name (CANN supports namespace-qualified tiling structs).
namespace tiling_detail {
#pragma pack(push, 8)
struct FusedQKNormRopeInterleavedTilingData {
  uint32_t coreNum = 0;    // block dim actually launched
  uint32_t b = 0;          // batch (leading dim of x)
  uint32_t s = 0;          // sequence length (cos/sin row count)
  uint32_t h = 0;          // x row length = nh * d
  uint32_t nh = 0;         // num_heads
  uint32_t d = 0;          // head_dim (fixed 128 this version)
  float epsilon = 1e-6;    // rms norm epsilon
  float invD = 0.0f;       // 1/d precomputed on host
  uint32_t dtypeFlag = 0;  // 0 = fp32 x/gamma/cos/sin, 1 = fp16
  uint32_t rowBlock = 0;   // rows per tile (16: the vnchwconv lane count)
};
#pragma pack(pop)
static_assert(sizeof(FusedQKNormRopeInterleavedTilingData) == 40, "tiling struct size");
}  // namespace tiling_detail

#endif  // OP_TILING_FUSED_QK_NORM_ROPE_INTERLEAVED_TILING_H
