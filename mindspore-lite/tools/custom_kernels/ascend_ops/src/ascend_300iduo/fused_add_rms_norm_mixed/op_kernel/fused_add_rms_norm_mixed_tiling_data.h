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

#ifndef FUSED_ADD_RMS_NORM_MIXED_TILING_DATA_H
#define FUSED_ADD_RMS_NORM_MIXED_TILING_DATA_H

#include <cstdint>

// Host/device shared tiling-data contract. The type lives in namespace
// tiling_detail and every reference (host tiling, REGISTER_TILING_DEFAULT /
// GET_TILING_DATA) uses the qualified name. Both the host tiling and the device
// kernel include this single definition, which keeps the host/device byte
// layout identical.
namespace tiling_detail {
constexpr uint32_t kTilingPackAlign = 8;  // host/device pack alignment (bytes)

#pragma pack(push, 8)
struct alignas(kTilingPackAlign) FusedAddRmsNormMixedTilingData {
  uint32_t coreNum;   // launched block dim
  uint32_t m;         // rows = product of all dims but the last
  uint32_t d;         // reduced last dim (multiple of 64)
  uint32_t rowBlock;  // rows per UB block (>=1, <= 8)
  float eps;          // added to the mean square
  float invD;         // 1 / d
  uint32_t reserved0;
  uint32_t reserved1;
};
#pragma pack(pop)
}  // namespace tiling_detail

static_assert(sizeof(tiling_detail::FusedAddRmsNormMixedTilingData) == 32, "tiling struct size");

#endif  // FUSED_ADD_RMS_NORM_MIXED_TILING_DATA_H
