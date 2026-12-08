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
// Host/device shared tiling data for InnerSwiGLUProj (dev2 pipeline design).
// POD, 8-byte aligned.  The struct lives in a namespace; CANN's standard-C++ tiling
// registration accepts a namespace-qualified type name (REGISTER_TILING_DEFAULT).
#ifndef INNER_SWIGLU_PROJ_TILING_DATA_H_
#define INNER_SWIGLU_PROJ_TILING_DATA_H_

#include <cstddef>
#include <cstdint>

namespace inner_swiglu_proj_tiling {
constexpr size_t kInnerSwiGLUProjTilingAlignBytes = 8;
constexpr size_t kInnerSwiGLUProjTilingSizeBytes = 64;
struct alignas(kInnerSwiGLUProjTilingAlignBytes) InnerSwiGLUProjTilingData {
  uint32_t m;        // rows of x1 / y
  uint32_t k;        // reduction dim
  uint32_t n;        // gate width = x2 last dim / 2
  uint32_t baseM;    // cube tile rows (rows of one L0C accumulator)
  uint32_t baseN;    // cube tile columns per gate half; the Mmad covers 2*baseN columns
  uint32_t kL1;      // K chunk per L0 fill / per Mmad (multiple of 16)
  uint32_t mTiles;   // m / baseM
  uint32_t nTiles;   // n / baseN  (one tile = one gate|up column pair)
  uint32_t coreNum;  // launched blockDim
  // ---- pipeline layout (dev2) ----
  // One gate|up column pair (2*baseN columns, 2*baseN/16 n-fractals) is the B-stationary unit.
  // The whole-K B of a column is split into nChunk = k/kL1 chunk-sized boxes of
  //   nf * kL1 * 16 half = 32 KB each (nf = 2*baseN/16).
  uint32_t nf;           // 2*baseN/16 n-fractals per Mmad (gate 0..nf/2-1, up nf/2..nf-1)
  uint32_t bResChunks;   // chunk boxes kept resident in ONE L1 B region (nChunk, or nChunk-bTail)
  uint32_t bTailChunks;  // chunk boxes reloaded per tile from GM (0 = every chunk is resident)
  uint32_t dblB;         // 1 = two resident B regions ping-pong across columns (needs bTailChunks>0)
  uint32_t aSlots;       // A L1 ping-pong depth (chunks prefetched ahead)
  uint32_t reserved0;
  uint32_t reserved1;
};
static_assert(sizeof(InnerSwiGLUProjTilingData) == kInnerSwiGLUProjTilingSizeBytes,
              "InnerSwiGLUProj tiling struct size");
}  // namespace inner_swiglu_proj_tiling

#endif  // INNER_SWIGLU_PROJ_TILING_DATA_H_
