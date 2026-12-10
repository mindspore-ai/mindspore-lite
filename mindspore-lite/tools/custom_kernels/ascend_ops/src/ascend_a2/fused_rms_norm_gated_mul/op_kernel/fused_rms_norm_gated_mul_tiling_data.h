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

/**
 * @file fused_rms_norm_gated_mul_tiling_data.h
 * @brief Host/device tiling-data contract for FusedRmsNormGatedMul (A2 / arch22).
 *
 * Wrapped in namespace tiling_detail so the type is not declared at global scope; all references
 * (REGISTER_TILING_DEFAULT / GET_TILING_DATA included) use the qualified name, which the CANN
 * tiling macros accept (same pattern as inner_gemma_rms_norm / fused_swi_glu).
 *
 * UB layout.  A row block is held in a PADDED layout: every row occupies dPad = ceil(d/64)*64
 * lanes, so a block of rows is a uniform [rows, dPad] tile of 64-lane chunks.  That makes the
 * reduction (per-row accumulate + one WholeReduceSum), the rstd broadcast (Brcb + level-0
 * broadcast Mul) and the element-wise chain all one or two instructions per block instead of
 * one per row.  dPad == d whenever d is a multiple of 64 (the deployment case, d = 128);
 * otherwise rows are copied with DataCopyPad and the pad lanes are zeroed per block.
 *
 * Footprint per [row, lane] element: two depth-3 fp16 input queues (12B) + a depth-2 fp16
 * output queue (4B, n16/t16/final-y scratch) + two fp32 full-block buffers (bufG, bufD) = 8B
 * + the fp32 row accumulator (2B) = ~26B/element.  Host tiling shrinks blockRows (multiple of 8,
 * <= kGatedNormMaxRows) until the block fits the 192KB AIV UB, and rejects the op when even 8
 * rows do not fit (d above 896, i.e. dPad at least 960).
 */

#ifndef FUSED_RMS_NORM_GATED_MUL_TILING_DATA_H
#define FUSED_RMS_NORM_GATED_MUL_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace tiling_detail {
constexpr uint32_t kTilingDataAlign = 8;            // tiling-data struct alignment (bytes)
constexpr int64_t kGatedNormMaxRows = 48;           // max UB block rows (multiple of 8: Brcb granularity)
constexpr int64_t kGatedNormMinRows = 8;            // smallest block tiling may shrink to
constexpr int64_t kGatedNormRepeatFp32 = 64;        // fp32 lanes covered by one vector repeat
constexpr int64_t kGatedNormBlkFp32 = 8;            // fp32 lanes in one 32B block
constexpr int64_t kGatedNormInDepth = 3;            // per-input queue depth (compute + 2-block prefetch)
constexpr int64_t kGatedNormOutDepth = 2;           // output queue depth
constexpr int64_t kGatedNormFp32Bufs = 2;           // full-block fp32 work buffers (bufG, bufD)
constexpr int64_t kGatedNormUbBytes = 192 * 1024;   // AIV UB per core
constexpr int64_t kGatedNormUbReserve = 16 * 1024;  // queue/tbuf alignment + event slack
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) FusedRmsNormGatedMulTilingData {
  int64_t rows;         // normalization rows = numel(x) / d
  int64_t d;            // last-dim size (= weight length); d % 8 == 0
  int64_t dPad;         // ceil(d / 64) * 64, UB row stride in elements
  int64_t rowsPerCore;  // contiguous rows handed to one AIV core
  int64_t blockRows;    // rows per UB block (multiple of 8, <= kGatedNormMaxRows)
  int64_t fullChunks;   // dPad / 64, 64-lane chunks per padded row
  float invD;           // 1.0f / d, host-computed
  float epsilon;        // rms denominator epsilon (attr, default 1e-6)
};
#pragma pack(pop)
}  // namespace tiling_detail

#endif  // FUSED_RMS_NORM_GATED_MUL_TILING_DATA_H
