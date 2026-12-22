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

#ifndef OP_TILING_FUSED_DUPLICATE_UPSAMPLE_TILING_H
#define OP_TILING_FUSED_DUPLICATE_UPSAMPLE_TILING_H

#include <stddef.h>
#include <stdint.h>

namespace tiling_detail {
constexpr uint32_t kDupTilingAlign = 8;
#pragma pack(push, 8)
struct alignas(kDupTilingAlign) FusedDuplicateUpsampleTilingData {
  uint32_t coreNum = 0;
  uint32_t mode = 0;  // 0 plain, 1 sel, 2 half
  uint32_t n = 0;
  uint32_t c1In = 0;
  uint32_t c1Out = 0;
  uint32_t h = 0;      // cropped rows (lh)
  uint32_t w = 0;      // cropped cols (lw)
  uint32_t tasks = 0;  // N * c1Out * h
  uint32_t srcH = 0;
  uint32_t srcW = 0;
  uint32_t oh = 0;
  uint32_t ow = 0;
};
#pragma pack(pop)
static_assert(sizeof(FusedDuplicateUpsampleTilingData) == 48, "tiling struct size");
static_assert(alignof(FusedDuplicateUpsampleTilingData) == kDupTilingAlign, "tiling struct alignment");
static_assert(offsetof(FusedDuplicateUpsampleTilingData, mode) == 4, "mode offset");
static_assert(offsetof(FusedDuplicateUpsampleTilingData, c1Out) == 16, "c1Out offset");
static_assert(offsetof(FusedDuplicateUpsampleTilingData, h) == 20, "h offset");
static_assert(offsetof(FusedDuplicateUpsampleTilingData, w) == 24, "w offset");
static_assert(offsetof(FusedDuplicateUpsampleTilingData, tasks) == 28, "tasks offset");
static_assert(offsetof(FusedDuplicateUpsampleTilingData, srcH) == 32, "srcH offset");
}  // namespace tiling_detail
#endif
