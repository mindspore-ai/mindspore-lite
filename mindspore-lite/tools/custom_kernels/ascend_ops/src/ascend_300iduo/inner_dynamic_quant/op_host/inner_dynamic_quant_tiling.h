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

#ifndef INNER_DYNAMIC_QUANT_TILING_H
#define INNER_DYNAMIC_QUANT_TILING_H

#include <cstdint>

// DynamicQuantTilingData lives in idq_tiling_detail and mirrors the kernel-side
// tiling data struct byte for byte: the byte stream the host writes here is
// read on the device via GET_TILING_DATA. Field order follows the upstream
// ops-nn definition (26 x uint32 then 17 x int64).
namespace idq_tiling_detail {
constexpr int kDynamicQuantTilingAlign = 8;
#pragma pack(push, 8)
struct alignas(kDynamicQuantTilingAlign) DynamicQuantTilingData {
  uint32_t coreNum;
  uint32_t rowLen;
  uint32_t headCoreNum;
  uint32_t rowPerHeadCore;
  uint32_t rowPerTailCore;
  uint32_t multiRowNumHeadCore;
  uint32_t multiRowNumTailCore;
  uint32_t innerLoopEle;    // column split width for the large path (4096)
  uint32_t innerLoopTimes;  // sizeH / innerLoopEle
  uint32_t innerLoopTail;   // sizeH % innerLoopEle
  uint32_t groupNum;
  uint32_t alignGroupNum;
  uint32_t hasSmooth;
  uint32_t unused;
  uint32_t ubSize;
  // 310P fields.
  uint32_t sizeH;        // last (row) dim of x
  uint32_t sizeX;        // sizeH padded to 16 (fp16 vector alignment)
  uint32_t sizeZOut;     // sizeH padded to 32 (int8 vector alignment)
  uint32_t sizeCopyRow;  // numCopyRow padded to 8
  uint32_t numCopyRow;   // rows per UB tile
  uint32_t numHeadCore;  // cores handling one extra full tile
  uint32_t numTailCore;
  uint32_t numHeadTimes;    // full tiles on a head core
  uint32_t numTailTimes;    // full tiles on a tail core
  uint32_t numLastTailRow;  // ragged rows left after all full tiles
  uint32_t alignType;       // 0 = align path, 1 = unalign path
  // Per-channel template fields (unused on 310P; kept for layout parity).
  int64_t totalBatchLen;
  int64_t mLen;
  int64_t mBlockSize;
  int64_t mTailBlockSize;
  int64_t mBlockNum;
  int64_t nLen;
  int64_t nBlockSize;
  int64_t nTailBlockSize;
  int64_t nBlockNum;
  int64_t nBaseSize;
  int64_t nBaseLoopNum;
  int64_t blockPerHead;
  int64_t blockPerTail;
  int64_t totalBlockNum;
  int64_t batchBlockSize;
  int64_t batchTailBlockSize;
  int64_t batchBlockNum;
};
#pragma pack(pop)
}  // namespace idq_tiling_detail

static_assert(sizeof(idq_tiling_detail::DynamicQuantTilingData) == 240,
              "tiling data must match the kernel-side struct (240 bytes)");

#endif  // INNER_DYNAMIC_QUANT_TILING_H
