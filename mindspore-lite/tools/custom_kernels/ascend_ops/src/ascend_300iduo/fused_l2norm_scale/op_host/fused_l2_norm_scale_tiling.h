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

#ifndef OP_TILING_FUSED_L2_NORM_SCALE_TILING_H
#define OP_TILING_FUSED_L2_NORM_SCALE_TILING_H

#include <stddef.h>
#include <stdint.h>

// Host-side mirror of the kernel tiling block. The struct lives in
// tiling_detail to keep the translation unit's global scope tidy; the host
// tiling unit refers to it as tiling_detail::FusedL2NormScaleTilingData. The
// device-side mirror is op_kernel/fused_l2_norm_scale_tiling_data.h.
//
// Fields:
//   coreNum   - launched block dim (AIV core count, dispatched as a unified
//               AICore task)
//   m         - flattened row count = product of all dims but the last one
//   d         - last (normalised) dim, multiple of 64
//   rowBlock  - rows per UB block (>=1, <= kMaxRowBlock)
//   eps       - attr, added to the sum of squares before the rsqrt
//   scale     - attr, multiplied into the normalised values
namespace tiling_detail {
constexpr uint32_t kTilingDataAlign = 8;  // CANN tiling-block alignment (bytes)
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) FusedL2NormScaleTilingData {
  uint32_t coreNum = 0;
  uint32_t m = 0;
  uint32_t d = 0;
  uint32_t rowBlock = 0;
  float eps = 1e-6f;
  float scale = 1.0f;
  uint32_t reserved0 = 0;
  uint32_t reserved1 = 0;
};
#pragma pack(pop)

// Size/layout are shared with the device-side mirror; the offset assertions
// make a field reorder or width change fail at compile time (the size assert
// alone cannot catch a same-width field swap).
static_assert(sizeof(FusedL2NormScaleTilingData) == 32, "tiling struct size");
static_assert(alignof(FusedL2NormScaleTilingData) == kTilingDataAlign, "tiling struct alignment");
static_assert(offsetof(FusedL2NormScaleTilingData, m) == 4, "tiling field m offset");
static_assert(offsetof(FusedL2NormScaleTilingData, d) == 8, "tiling field d offset");
static_assert(offsetof(FusedL2NormScaleTilingData, rowBlock) == 12, "tiling field rowBlock offset");
static_assert(offsetof(FusedL2NormScaleTilingData, eps) == 16, "tiling field eps offset");
static_assert(offsetof(FusedL2NormScaleTilingData, scale) == 20, "tiling field scale offset");
}  // namespace tiling_detail

#endif  // OP_TILING_FUSED_L2_NORM_SCALE_TILING_H
