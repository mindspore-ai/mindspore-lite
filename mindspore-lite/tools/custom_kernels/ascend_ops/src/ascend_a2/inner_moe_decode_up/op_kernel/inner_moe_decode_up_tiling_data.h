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

/* inner_moe_decode_up_tiling_data.h Host/device tiling-data contract for
 * InnerMoeDecodeUp (one decode token's gate/up GEMV + swiglu over the top-k
 * selected experts). */

#ifndef INNER_MOE_DECODE_UP_TILING_DATA_H
#define INNER_MOE_DECODE_UP_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

// Tile constants and the host/device tiling-data struct live in a named
// namespace so the type stays out of the global scope. The header is shared
// by the host tiling and the device kernel; CANN's REGISTER_TILING_DEFAULT /
// GET_TILING_DATA accept the qualified type (see the kernel entry).
namespace inner_moe_decode_up_tiling_detail {

// One WRS step reduces a 64-lane fp32 window; a row dot is that window's
// H/64 partials folded by a second WRS, so the op requires H to be a
// power-of-two multiple of 64 (H = 2048 at the deployed TP-4 geometry).
constexpr int64_t INNER_MOE_DECODE_UP_RED_LANES = 64;

constexpr uint64_t INNER_MOE_DECODE_UP_STRUCT_ALIGNAS = 8;
#pragma pack(push, 8)
struct alignas(INNER_MOE_DECODE_UP_STRUCT_ALIGNAS) InnerMoeDecodeUpTilingData {
  int64_t H;  // hidden width (dot length)
  int64_t I;  // per-rank moe intermediate (one swiglu half)
  int64_t E;  // number of experts
  int64_t TOPK;
  int64_t usedCoreNum;
};
#pragma pack(pop)

}  // namespace inner_moe_decode_up_tiling_detail
static_assert(sizeof(inner_moe_decode_up_tiling_detail::InnerMoeDecodeUpTilingData) == 40, "tiling struct size");

#endif
