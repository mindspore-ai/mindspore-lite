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

#ifndef INNER_DYNAMIC_QUANT_TILING_DATA_H
#define INNER_DYNAMIC_QUANT_TILING_DATA_H

#include <cstdint>

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// DynamicQuantTilingData lives in idq_tiling_detail and mirrors the host-side
// tiling data struct byte for byte. The vendored 310P kernel headers import
// the unqualified name into DynamicQuantNDOpt below; the kernel entry registers
// the fully qualified name. The field order/size mirrors the upstream ops-nn
// definition (static_assert on sizeof keeps the two in sync).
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
  uint32_t innerLoopEle;
  uint32_t innerLoopTimes;
  uint32_t innerLoopTail;
  uint32_t groupNum;
  uint32_t alignGroupNum;
  uint32_t hasSmooth;
  uint32_t unused;
  uint32_t ubSize;
  // 310P fields.
  uint32_t sizeH;
  uint32_t sizeX;
  uint32_t sizeZOut;
  uint32_t sizeCopyRow;
  uint32_t numCopyRow;
  uint32_t numHeadCore;
  uint32_t numTailCore;
  uint32_t numHeadTimes;
  uint32_t numTailTimes;
  uint32_t numLastTailRow;
  uint32_t alignType;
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

static_assert(sizeof(idq_tiling_detail::DynamicQuantTilingData) == 240, "tiling data must match the host-side struct");

namespace DynamicQuantNDOpt {
using namespace AscendC;  // NOLINT(build/namespaces): AscendC kernels are written inside the AscendC namespace
using idq_tiling_detail::DynamicQuantTilingData;

// Referenced by the vendored 310P headers; the upstream base header defines the
// same value. Clamps the row scale to 0 for all-zero rows instead of dividing.
constexpr float DYNAMIC_QUANT_EPSINON = 1e-12;
}  // namespace DynamicQuantNDOpt

#endif  // INNER_DYNAMIC_QUANT_TILING_DATA_H
