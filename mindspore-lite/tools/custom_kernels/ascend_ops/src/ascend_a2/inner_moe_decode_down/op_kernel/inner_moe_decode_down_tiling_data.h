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

/* inner_moe_decode_down_tiling_data.h Host/device tiling-data contract for
 * InnerMoeDecodeDown (one decode token's weighted sum of the top-k selected
 * experts' down projections). */

#ifndef INNER_MOE_DECODE_DOWN_TILING_DATA_H
#define INNER_MOE_DECODE_DOWN_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

// Tile constants and the host/device tiling-data struct live in a named
// namespace so the type stays out of the global scope, matching the other A2
// custom operators.  CANN's REGISTER_TILING_DEFAULT / GET_TILING_DATA accept
// the qualified type (see the kernel entry).
namespace inner_moe_decode_down_tiling_detail {

// The output width is cut into row blocks of `rowsPerBlock` rows; each block
// is reduced with whole-vector repeats of 64 fp32 lanes (one WRS per row).
// The host picks the block height from the UB budget: the largest candidate
// that fits, so the per-block fixed cost is paid as rarely as possible.
constexpr int64_t INNER_MOE_DECODE_DOWN_MAX_ROWS_PER_BLOCK = 64;
constexpr int64_t INNER_MOE_DECODE_DOWN_MIN_ROWS_PER_BLOCK = 16;
constexpr int64_t INNER_MOE_DECODE_DOWN_RED_LANES = 64;

constexpr uint64_t INNER_MOE_DECODE_DOWN_STRUCT_ALIGNAS = 8;
#pragma pack(push, 8)
struct alignas(INNER_MOE_DECODE_DOWN_STRUCT_ALIGNAS) InnerMoeDecodeDownTilingData {
  int64_t I;  // per-rank moe intermediate (dot length)
  int64_t H;  // hidden width (number of output rows)
  int64_t E;  // number of experts
  int64_t TOPK;
  int64_t usedCoreNum;
  int64_t rowsPerBlock;         // output rows per block (H % rowsPerBlock == 0)
  int64_t rowBlocksPerCoreMax;  // ceil((H/rowsPerBlock) / usedCoreNum), sizes the acc UB buffer
};
#pragma pack(pop)

}  // namespace inner_moe_decode_down_tiling_detail

#endif
