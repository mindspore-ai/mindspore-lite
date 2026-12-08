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

#ifndef INNER_CHUNK_GATED_DELTA_RULE_TILING_DATA_H
#define INNER_CHUNK_GATED_DELTA_RULE_TILING_DATA_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// Device-side tiling-data contract, mirrored byte-for-byte by
// op_host/inner_chunk_gated_delta_rule_tiling.h. Both live in namespace
// inner_cgdr_tiling_detail so the type is not declared at global scope; the kernel
// entry passes the qualified type to REGISTER_TILING_DEFAULT / GET_TILING_DATA.
// kTilingDataAlign is the 8-byte packing CANN assumes for the host->device tiling
// byte stream; both #pragma pack and alignas must use the same value.
namespace inner_cgdr_tiling_detail {
constexpr int kTilingDataAlign = 8;
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) InnerChunkGatedDeltaRuleTilingData {
  uint32_t vectorCoreNum;
  uint32_t ubCalSize;
  uint32_t ubRestBytes;
  uint32_t t;    // total sequence length
  uint32_t hqk;  // number of q/k heads
  uint32_t dk;   // key head dim
  uint32_t hv;   // number of value heads
  uint32_t dv;   // value head dim
  uint32_t chunkSize;
  uint32_t numChunks;
  uint32_t b;  // batch size
  uint32_t padSize;
  uint32_t hasGamma;  // optional g input is present
  float scaleValue;
  uint32_t vStep;  // tile size for V dimension in state processing
  uint32_t debug;  // debug print flag
};
#pragma pack(pop)
}  // namespace inner_cgdr_tiling_detail
static_assert(sizeof(inner_cgdr_tiling_detail::InnerChunkGatedDeltaRuleTilingData) == 64, "tiling struct size");

#endif  // INNER_CHUNK_GATED_DELTA_RULE_TILING_DATA_H
