/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file inner_kv_rms_norm_rope_cache_tiling_data.h
 * @brief Tiling data for the fused Inner decode KV prelude kernel.
 */

#ifndef INNER_KV_RMS_NORM_ROPE_CACHE_TILING_DATA_H
#define INNER_KV_RMS_NORM_ROPE_CACHE_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// cppcheck-suppress syntaxError ; cppcheck assumes a standalone .h is C, every includer is C++.
namespace InnerKv {
// Tiling blob shared verbatim by the op host and the kernel TU. The CANN
// tiling macros (REGISTER_TILING_DEFAULT / GET_TILING_DATA) accept a qualified
// type name, so the struct can live in this namespace.
constexpr uint32_t INNER_KV_TILING_ALIGNAS = 8;  // tiling-data struct alignment (bytes)
#pragma pack(push, 8)
struct alignas(INNER_KV_TILING_ALIGNAS) InnerKvRmsNormRopeCacheTilingData {
  int64_t numHead = 0;       // H: kv head count (GQA)
  int64_t cacheLen = 0;      // L: cache positions per head
  int64_t headDim = 0;       // D: head dim (power of two, multiple of 16)
  int64_t kvOffset = 0;      // element offset of the k block inside flattened qkv
  int64_t totalRows = 0;     // H * L flat cache rows
  int64_t rowsPerCore = 0;   // ceil(totalRows / blockDim)
  int64_t tileRows = 0;      // rows per copy tile (double buffered, <= 32KB per tile)
  int64_t indexIsInt32 = 0;  // 1: index input is DT_INT32, 0: DT_INT64
  float reciprocal = 0.0f;   // 1.0f / headDim
  float epsilon = 0.0f;      // rms epsilon (attr)
};
#pragma pack(pop)
}  // namespace InnerKv

#endif  // INNER_KV_RMS_NORM_ROPE_CACHE_TILING_DATA_H
