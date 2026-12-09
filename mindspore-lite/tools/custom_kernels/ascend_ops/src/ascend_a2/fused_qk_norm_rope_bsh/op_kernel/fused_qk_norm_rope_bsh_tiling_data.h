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

/**
 * @file fused_qk_norm_rope_bsh_tiling_data.h
 * @brief Host/device tiling-data contract for FusedQKNormRopeBSH (A2 / arch22).
 *
 * Wrapped in namespace tiling_detail so the type is not declared at global scope; all references
 * (REGISTER_TILING_DEFAULT / GET_TILING_DATA included) use the qualified name, which the CANN
 * tiling macros accept (same pattern as inner_gemma_rms_norm / fused_causal_conv_silu).
 *
 * The block unit is a TOKEN: q[m, :] (hq * d contiguous) followed by k[m, :] (hkv * d
 * contiguous), so every head row of a block shares one half-form rotary (cos, sin) row of
 * `half` elements. tokenBlock tokens are staged per UB round.
 */

#ifndef FUSED_QK_NORM_ROPE_BSH_TILING_DATA_H
#define FUSED_QK_NORM_ROPE_BSH_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace tiling_detail {
constexpr uint32_t kFusedQKNormRopeBSHTilingAlign = 8;  // tiling-data struct alignment (bytes)
#pragma pack(push, 8)
struct alignas(kFusedQKNormRopeBSHTilingAlign) FusedQKNormRopeBSHTilingData {
  uint32_t tokens;        // product of the leading dims (q rows = tokens * hq)
  uint32_t hq;            // q heads (q tail dim / d)
  uint32_t hkv;           // k heads (k tail dim / d)
  uint32_t d;             // head dim (deployment 256; multiple of 64)
  uint32_t half;          // rot / 2: cos/sin half-table width (NeoX rotate-half)
  uint32_t tokenBlock;    // tokens staged per UB block
  uint32_t coreNum;       // AIV cores actually launched (blockDim)
  uint32_t rowsPerToken;  // hq + hkv
  uint32_t reduceHalves;  // d / 64: number of vcadd repeats per row
  float epsilon;          // RMSNorm epsilon (attr, default 1e-6)
  float invD;             // 1.0f / d, host-computed (avoids a device-side divide)
  uint32_t reserved0;     // reserved
  uint32_t reserved1;     // reserved
};
#pragma pack(pop)
}  // namespace tiling_detail

#endif  // FUSED_QK_NORM_ROPE_BSH_TILING_DATA_H
