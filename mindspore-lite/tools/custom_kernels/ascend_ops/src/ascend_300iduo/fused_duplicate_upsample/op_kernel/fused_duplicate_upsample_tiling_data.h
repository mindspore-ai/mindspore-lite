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

#ifndef FUSED_DUPLICATE_UPSAMPLE_TILING_DATA_H
#define FUSED_DUPLICATE_UPSAMPLE_TILING_DATA_H

#include <cstddef>
#include <cstdint>
#include "kernel_operator.h"  // NOLINT(build/include_subdir)

namespace tiling_detail {
constexpr uint32_t kDupTilingAlign = 8;
#pragma pack(push, 8)
struct alignas(kDupTilingAlign) FusedDuplicateUpsampleTilingData {
  uint32_t coreNum;
  uint32_t mode;  // 0 plain, 1 sel, 2 half
  uint32_t n;
  uint32_t c1In;
  uint32_t c1Out;
  uint32_t h;      // cropped rows (lh)
  uint32_t w;      // cropped cols (lw)
  uint32_t tasks;  // N * c1Out * h
  uint32_t srcH;
  uint32_t srcW;
  uint32_t oh;
  uint32_t ow;
};
#pragma pack(pop)
static_assert(sizeof(FusedDuplicateUpsampleTilingData) == 48, "tiling struct size");
static_assert(alignof(FusedDuplicateUpsampleTilingData) == kDupTilingAlign, "tiling struct alignment");
}  // namespace tiling_detail
#endif  // FUSED_DUPLICATE_UPSAMPLE_TILING_DATA_H
