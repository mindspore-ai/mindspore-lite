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

#ifndef FUSED_L2_NORM_SCALE_TILING_DATA_H
#define FUSED_L2_NORM_SCALE_TILING_DATA_H

#include <cstddef>
#include <cstdint>

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// Device-side mirror of the host tiling block. The struct lives in
// tiling_detail; the kernel entry registers it as
// tiling_detail::FusedL2NormScaleTilingData. The host-side mirror is
// op_host/fused_l2_norm_scale_tiling.h.
namespace tiling_detail {
constexpr uint32_t kTilingDataAlign = 8;  // CANN tiling-block alignment (bytes)
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) FusedL2NormScaleTilingData {
  uint32_t coreNum;   // launched block dim (AIV core count, AICore task)
  uint32_t m;         // rows = product of all dims but the last
  uint32_t d;         // reduced last dim (multiple of 64)
  uint32_t rowBlock;  // rows per UB block (>=1, <= 64)
  float eps;          // added to the sum of squares
  float scale;        // output scale (Qwen3.5: 1/sqrt(128))
  uint32_t reserved0;
  uint32_t reserved1;
};
#pragma pack(pop)

// Size/layout are shared with the host-side mirror; the offset assertions make
// a field reorder or width change fail at compile time (the size assert alone
// cannot catch a same-width field swap).
static_assert(sizeof(FusedL2NormScaleTilingData) == 32, "tiling struct size");
static_assert(alignof(FusedL2NormScaleTilingData) == kTilingDataAlign, "tiling struct alignment");
static_assert(offsetof(FusedL2NormScaleTilingData, m) == 4, "tiling field m offset");
static_assert(offsetof(FusedL2NormScaleTilingData, d) == 8, "tiling field d offset");
static_assert(offsetof(FusedL2NormScaleTilingData, rowBlock) == 12, "tiling field rowBlock offset");
static_assert(offsetof(FusedL2NormScaleTilingData, eps) == 16, "tiling field eps offset");
static_assert(offsetof(FusedL2NormScaleTilingData, scale) == 20, "tiling field scale offset");
}  // namespace tiling_detail

#endif  // FUSED_L2_NORM_SCALE_TILING_DATA_H
