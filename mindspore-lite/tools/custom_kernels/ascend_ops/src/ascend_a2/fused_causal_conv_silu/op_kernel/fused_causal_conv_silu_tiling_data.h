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

/* fused_causal_conv_silu_tiling_data.h Host/device tiling-data contract for FusedCausalConvSilu. */

#ifndef FUSED_CAUSAL_CONV_SILU_TILING_DATA_H
#define FUSED_CAUSAL_CONV_SILU_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

// Tile constants and the host/device tiling-data struct live in a named namespace
// (to keep the type out of the global scope). The header is shared by the host tiling and the device
// kernel; CANN's REGISTER_TILING_DEFAULT / GET_TILING_DATA accept the qualified type
// (see the kernel entry).
namespace fused_causal_conv_silu_tiling_detail {
constexpr int64_t kFusedConvTileC = 512;
constexpr int64_t kFusedConvTileTR = 16;
constexpr uint64_t kFusedCausalConvSiluAlign = 8;
#pragma pack(push, 8)
struct alignas(kFusedCausalConvSiluAlign) FusedCausalConvSiluTilingData {
  int64_t T;
  int64_t C;
  int64_t S;
  int64_t K;
  int64_t usedCoreNum;
};
#pragma pack(pop)
}  // namespace fused_causal_conv_silu_tiling_detail
static_assert(sizeof(fused_causal_conv_silu_tiling_detail::FusedCausalConvSiluTilingData) == 40, "tiling struct size");

#endif
