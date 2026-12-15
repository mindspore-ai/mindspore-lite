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

#ifndef FUSED_SWI_GLU_TILING_DATA_H
#define FUSED_SWI_GLU_TILING_DATA_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// The tiling struct lives in namespace fused_swi_glu_tiling to keep the global
// namespace free (clean-code rule); the kernel entry references it through the
// fully qualified name. Mirrored by op_host/fused_swi_glu_tiling.h
// (byte-identical, locked by the same static_assert on both sides).
namespace fused_swi_glu_tiling {
constexpr int kTilingAlign = 8;
#pragma pack(push, 8)
struct alignas(kTilingAlign) FusedSwiGluTilingData {
  uint64_t totalElems;  // flattened element count (product of storage dims)
  uint32_t coreNum;     // number of cores used (blockDim)
  uint32_t chunkElems;  // elements per UB chunk (multiple of 16, fits UB)
  uint32_t m;           // logical rows (product of the leading dims)
  uint32_t n;           // logical last dim (inter size, multiple of 16)
  uint32_t reserved0;   // reserved
  uint32_t reserved1;   // reserved
};
#pragma pack(pop)
}  // namespace fused_swi_glu_tiling

static_assert(sizeof(fused_swi_glu_tiling::FusedSwiGluTilingData) == 32,
              "tiling data must stay 32B to match the host-side struct");

#endif  // FUSED_SWI_GLU_TILING_DATA_H
