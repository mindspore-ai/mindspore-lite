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

/* inner_hyperconn_group_norm_tiling_data.h Host/device tiling-data contract for
   InnerHyperconnGroupNorm (ascend910b, AIV vector kernel). */

#ifndef INNER_HYPERCONN_GROUP_NORM_TILING_DATA_H
#define INNER_HYPERCONN_GROUP_NORM_TILING_DATA_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

// Vector-kernel constants and the host/device tiling-data struct live in a
// named namespace so the type never lands in the global scope. The header is
// shared by host tiling and the device kernel; CANN's REGISTER_TILING_DEFAULT /
// GET_TILING_DATA accept the qualified type (see the kernel entry).
namespace inner_hyperconn_group_norm_tiling_detail {
constexpr int64_t HGN_ALIGN_LANES = 64;       // reduce operates on 64-lane fp32 windows
constexpr int64_t HGN_MAX_ROWS_PER_CORE = 8;  // row-block cap per core (UB bound)
constexpr int64_t HGN_MAX_STREAMS = 16;       // Brcb fill + fixed UB scale with numStreams
constexpr int64_t HGN_ONES_LANES = 64;        // fp32 ones buffer (Div broadcast src0)
constexpr int64_t HGN_BRCB_BLK = 8;           // fp32 lanes per 32B block (Brcb fill width)
constexpr int64_t HGN_BF16_BYTES = 2;         // element size of the bf16 UB buffers
constexpr int64_t HGN_FP32_BYTES = 4;         // element size of the fp32 UB buffers

constexpr uint64_t INNER_HYPERCONN_GROUP_NORM_STRUCT_ALIGNAS = 8;
#pragma pack(push, 8)
struct alignas(INNER_HYPERCONN_GROUP_NORM_STRUCT_ALIGNAS) InnerHyperconnGroupNormTilingData {
  int64_t rows;        // B*T (all leading dims flattened)
  int64_t cols;        // last-dim width = numStreams * groupSize (8192 in the model)
  int64_t groupSize;   // per-stream width (2048 in the model)
  int64_t numStreams;  // cols / groupSize (4 in the model)
  int64_t rowsPerCore;
  int64_t usedCoreNum;
  float eps;        // rms_norm epsilon
  float avgFactor;  // 1 / groupSize (fp32 constant mul, mirrors the vendor norm)
};
#pragma pack(pop)
}  // namespace inner_hyperconn_group_norm_tiling_detail
static_assert(sizeof(inner_hyperconn_group_norm_tiling_detail::InnerHyperconnGroupNormTilingData) == 56,
              "tiling struct size");

#endif
