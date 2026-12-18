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

/* fused_kv_row_write_tiling_data.h Host/device tiling-data contract for
 * FusedKvRowWrite (single decode row written into a preallocated KV pool). */

#ifndef FUSED_KV_ROW_WRITE_TILING_DATA_H
#define FUSED_KV_ROW_WRITE_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

// Tile constants and the host/device tiling-data struct live in a named
// namespace so the type stays out of the global scope, matching the other A2
// custom operators.  CANN's REGISTER_TILING_DEFAULT / GET_TILING_DATA accept
// the qualified type (see the kernel entry).
namespace fused_kv_row_write_tiling_detail {

constexpr uint64_t FUSED_KV_ROW_WRITE_STRUCT_ALIGNAS = 8;
#pragma pack(push, 8)
struct alignas(FUSED_KV_ROW_WRITE_STRUCT_ALIGNAS) FusedKvRowWriteTilingData {
  int64_t B;
  int64_t H;
  int64_t L;
  int64_t W;
  int64_t usedCoreNum;
};
#pragma pack(pop)

}  // namespace fused_kv_row_write_tiling_detail

#endif
