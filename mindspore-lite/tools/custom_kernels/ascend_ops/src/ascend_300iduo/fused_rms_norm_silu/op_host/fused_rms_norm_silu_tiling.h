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

#ifndef OP_TILING_FUSED_RMS_NORM_SILU_TILING_H
#define OP_TILING_FUSED_RMS_NORM_SILU_TILING_H

#include <stddef.h>
#include <stdint.h>

namespace tiling_detail {
constexpr uint32_t kTilingDataAlign = 8;
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) FusedRmsNormSiluTilingData {
  uint32_t coreNum = 0;
  uint32_t c1 = 0;
  uint32_t pixels = 0;  // H * W
  uint32_t pc = 0;      // pixels per chunk
  uint32_t reserved0 = 0;
  uint32_t reserved1 = 0;
};
#pragma pack(pop)
static_assert(sizeof(FusedRmsNormSiluTilingData) == 24, "tiling struct size");
static_assert(alignof(FusedRmsNormSiluTilingData) == kTilingDataAlign, "tiling struct alignment");
static_assert(offsetof(FusedRmsNormSiluTilingData, c1) == 4, "c1 offset");
static_assert(offsetof(FusedRmsNormSiluTilingData, pixels) == 8, "pixels offset");
static_assert(offsetof(FusedRmsNormSiluTilingData, pc) == 12, "pc offset");
}  // namespace tiling_detail
#endif
