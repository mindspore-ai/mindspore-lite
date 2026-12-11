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
// TILE_C is ONE vector repeat wide (64 fp32 = 256B), which is what lets the conv taps be a
// single repeat-form instruction per tap: the 64-channel weight slice is the repeat length, so
// src1RepStride=0 broadcasts it and every repeat walks the next panel row contiguously. With
// TILE_C=512 the same op degenerated into TILE_C/64 group instructions of TR repeats, and the
// 512-wide fp32 panels made each repeat stride over 2KB (measured 15.6 us/pass vs 9.1).
// TR then trades x-window overlap (3 rows of 131, 2.3%) against UB traffic and unit count;
// 128 rows keeps nUnits = (C/64)*(T/128) = 2048 at C=8192/T=2048, the same balance as before.
constexpr int64_t kFusedConvTileC = 64;

constexpr int64_t kFusedConvTileTR = 128;

constexpr uint64_t kFusedCausalConvSiluAlign = 8;
#pragma pack(push, 8)
struct alignas(kFusedCausalConvSiluAlign) FusedCausalConvSiluTilingData {
  int64_t T;
  int64_t C;
  int64_t S;
  int64_t K;
  int64_t usedCoreNum;
  int64_t isFp16;  // 1 = x/weight/bias/conv_state_in/y/conv_state are FP16; 0 = BF16 (both share fp32 math)
};
#pragma pack(pop)
}  // namespace fused_causal_conv_silu_tiling_detail
static_assert(sizeof(fused_causal_conv_silu_tiling_detail::FusedCausalConvSiluTilingData) == 48, "tiling struct size");

#endif
