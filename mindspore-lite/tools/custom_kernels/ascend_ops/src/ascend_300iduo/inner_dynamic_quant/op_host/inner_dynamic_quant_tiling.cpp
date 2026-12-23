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

/*!
 * \brief 310P tiling for InnerDynamicQuant, ported from the upstream ops-nn
 * DynamicQuantTiling310P implementation.
 *
 * Row split: each core handles numHeadTimes/numTailTimes UB-sized tiles of
 * numCopyRow rows (numCopyRow = 8 * k), with one core also taking the ragged
 * last (rows % numCopyRow) rows. Three kernels are selected by tiling key:
 *   10100 align    rows split evenly, no ragged tail, whole row fits the UB
 *   11000 unalign  ragged tail and/or sizeH not group-aligned
 *   11001 large    whole row too wide for the UB, split into column chunks
 *
 * x may be fp16 or fp32 (one kernel binary per dtype combination). For both
 * dtypes the "large" path starts as soon as eight whole rows no longer fit the
 * actual UB (sizeH above ~5470 for fp16 and ~3200 for fp32 on a 256 KB UB);
 * fp16 then uses 4096-wide column chunks and fp32 2048-wide chunks, shrunk
 * further when the platform reports a smaller UB.
 */

#include <cstdint>
#include <cstdio>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "inner_dynamic_quant_tiling.h"  // NOLINT(build/include_subdir)

// The vendor opbuild include closure does not pull in CANN's op_common log
// headers, so provide the minimal OP_LOGE surface the tiling source uses.
#define OP_LOGE(opName, ...)                      \
  do {                                            \
    (void)(opName);                               \
    fprintf(stderr, "[IDQ][ERROR] " __VA_ARGS__); \
    fprintf(stderr, "\n");                        \
  } while (0)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
constexpr uint32_t kXInput = 0;
constexpr size_t kMinInputRank = 2;

// Kernel shape/UB constants (mirror the vendored 310P kernel headers).
constexpr uint32_t kAlignSize = 32;     // int8 / 32B vector alignment
constexpr uint32_t kAlignNumX = 16;     // fp16 32B alignment
constexpr uint32_t kAlignNumXFp32 = 8;  // fp32 32B alignment
constexpr uint32_t kAlignNumScale = 8;  // rows per scale-copy group
constexpr uint32_t kFp16BufScale = 2;   // fp16 bytes per element
constexpr uint32_t kFp32BufScale = 4;   // fp32 bytes per element
constexpr uint32_t kHeadSpace = 10240;
constexpr uint32_t kCopyRowScale = 5;  // fp16 in (2) + fp32 temp (2) + int8 out (1)
// fp32 in is double-buffered (8 B/ele) + int8 out (1 B/ele) + scale (4 B/row).
constexpr uint32_t kCopyRowFp32Scale = 9;
constexpr uint32_t kFp32RowExtraBytes = 4;
constexpr uint32_t kCopyRowLong = 64;
constexpr uint32_t kCopyRowShort = 192;
constexpr uint32_t kLenHLong = 512;
constexpr uint32_t kLenHShort = 64;
constexpr uint32_t kRowSuitMul = 2;
constexpr uint32_t kRowSuitDiv = 7;
constexpr uint32_t kRowSuitAdd = 213;
constexpr uint32_t kStatusAlign = 0;
constexpr uint32_t kStatusUnalign310P = 1;
constexpr uint32_t kFp16LargeInnerLoopEle = 4096;
constexpr uint32_t kFp32LargeInnerLoopEle = 2048;
// Large-path UB per column element for 8 copied rows (in x2 + int8 out + the
// fp16/fp32 row temporaries): 78 B for fp32 x, 46 B for fp16 x.
constexpr uint32_t kFp32LargeBytesPerEle = 78;
constexpr uint32_t kFp16LargeBytesPerEle = 46;
constexpr uint64_t kTilingKeyBase = 10000;
constexpr uint64_t kTilingKeyUnalignMode = 1000;  // +1000 for the unalign kernel
constexpr uint64_t kTilingKeyAlign = 100;         // +100 for the align kernel
constexpr uint64_t kTilingKeyLarge = 1;           // +1 for the large (column-split) kernel
constexpr uint32_t kMinCoreNum = 1;

uint32_t RoundUp(uint64_t size, uint64_t divisor = kAlignSize) {
  if (divisor == 0 || size + divisor - 1 < size) {
    return static_cast<uint32_t>(size);
  }
  return static_cast<uint32_t>((size + divisor - 1) / divisor * divisor);
}

uint32_t CeilDiv(uint64_t dividend, uint64_t divisor) {
  return divisor == 0 ? 0 : static_cast<uint32_t>((dividend + divisor - 1) / divisor);
}

bool GetPlatformInfo(TilingContext *context, uint32_t &aivNum, uint32_t &ubSize) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  aivNum = platform.GetCoreNumAiv();
  if (aivNum == 0) {
    aivNum = platform.GetCoreNum();
  }
  uint64_t ub = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
  ubSize = static_cast<uint32_t>(ub);
  return aivNum > 0 && ubSize > 0;
}

// Flatten the leading dims of x into rows and take the last dim as sizeH.
graphStatus ParseShape(TilingContext *context, uint64_t &rows, uint32_t &sizeH) {
  auto xShape = context->GetInputShape(kXInput);
  if (xShape == nullptr) {
    return GRAPH_FAILED;
  }
  auto storage = xShape->GetStorageShape();
  size_t dims = storage.GetDimNum();
  if (dims < kMinInputRank) {
    OP_LOGE(context->GetNodeName(), "InnerDynamicQuant input x must have at least 2 dims");
    return GRAPH_FAILED;
  }
  uint64_t r = 1;
  for (size_t i = 0; i + 1 < dims; ++i) {
    int64_t d = storage.GetDim(i);
    if (d < 0 || (d != 0 && r > UINT64_MAX / static_cast<uint64_t>(d))) {
      return GRAPH_FAILED;
    }
    r *= static_cast<uint64_t>(d);
  }
  int64_t h = storage.GetDim(dims - 1);
  if (h <= 0 || h > static_cast<int64_t>(UINT32_MAX)) {
    return GRAPH_FAILED;
  }
  rows = r;
  sizeH = static_cast<uint32_t>(h);
  return GRAPH_SUCCESS;
}

bool CheckDtype(TilingContext *context, bool &isFp32) {
  auto xDesc = context->GetInputDesc(kXInput);
  if (xDesc == nullptr) {
    return false;
  }
  ge::DataType dtype = xDesc->GetDataType();
  if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
    OP_LOGE(context->GetNodeName(), "InnerDynamicQuant on Atlas 300I Duo only supports float16 / float32 x");
    return false;
  }
  isFp32 = (dtype == ge::DT_FLOAT);
  return true;
}

// Flag values mirror the OpDef default (DT_INT8 == 2); only int8 is supported.
bool CheckDstType(TilingContext *context) {
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return true;
  }
  auto dstType = attrs->GetAttrPointer<int64_t>(0);
  if (dstType != nullptr && *dstType != static_cast<int64_t>(ge::DT_INT8)) {
    OP_LOGE(context->GetNodeName(), "InnerDynamicQuant on Atlas 300I Duo only supports dst_type=2 (DT_INT8)");
    return false;
  }
  return true;
}

// Derive numCopyRow from the UB budget and clamp it. The fp16 budget and clamp
// chain are exactly upstream's SetSuitNumCopyRow; fp32 accounts for its wider
// input buffer plus the fp16/fp32 row temporaries.
void SetSuitNumCopyRow(idq_tiling_detail::DynamicQuantTilingData *td, uint32_t ubSize, bool isFp32) {
  td->sizeX = RoundUp(td->sizeH, isFp32 ? kAlignNumXFp32 : kAlignNumX);
  td->sizeZOut = RoundUp(td->sizeH);
  td->ubSize = ubSize;

  if (isFp32) {
    // Per-row: double-buffered fp32 in (2 x 4 B) + int8 out (1 B) + scale (4 B).
    uint32_t perRowBytes = td->sizeX * kCopyRowFp32Scale + kFp32RowExtraBytes;
    // Whole-row: fp16 staging + fp32 max temp.
    uint64_t fixedBytes = static_cast<uint64_t>(td->sizeX) * (kFp16BufScale + kFp32BufScale) + kHeadSpace;
    if (fixedBytes >= ubSize) {
      td->numCopyRow = 0;
      return;
    }
    td->numCopyRow = static_cast<uint32_t>((ubSize - fixedBytes) / perRowBytes);
  } else {
    uint32_t perRowBytes = td->sizeX * kCopyRowScale;
    uint32_t fp16Bytes = td->sizeX * kFp16BufScale;
    if (fp16Bytes + kHeadSpace >= ubSize) {
      td->numCopyRow = 0;
      return;
    }
    td->numCopyRow = (ubSize - fp16Bytes - kHeadSpace) / perRowBytes;
  }

  // Keep the uint32 wrap exactly as upstream: for wide rows rowSuit wraps
  // large, which simply disables the middle clamp below.
  uint32_t rowSuit = kRowSuitAdd - td->sizeX * kRowSuitMul / kRowSuitDiv;
  rowSuit = rowSuit - rowSuit % kAlignNumScale;

  if (td->numCopyRow > kCopyRowLong && td->sizeX >= kLenHLong) {
    td->numCopyRow = kCopyRowLong;
  } else if (td->numCopyRow > rowSuit && rowSuit > kAlignNumScale && td->sizeX >= kLenHShort) {
    td->numCopyRow = rowSuit;
  } else if (td->numCopyRow > kCopyRowShort && td->sizeX < kLenHShort && td->sizeX > kAlignNumScale) {
    td->numCopyRow = kCopyRowShort;
  } else if (td->numCopyRow > kAlignNumScale) {
    td->numCopyRow = td->numCopyRow - td->numCopyRow % kAlignNumScale;
  }

  // The upstream fp16 budget ignores the per-row scale buffer and the fp32 row
  // temp that InitQueue also reserves (unused on 310P but still allocated), so
  // a narrow band of H (e.g. 2944..3072) over-subscribes the UB. Shrink the
  // tile to the real allocation; this is a no-op wherever upstream already fits.
  uint64_t totalRowBytes =
    static_cast<uint64_t>(td->sizeX) * (isFp32 ? kCopyRowFp32Scale : kCopyRowScale) + kFp32RowExtraBytes;
  uint64_t totalFixedBytes = static_cast<uint64_t>(td->sizeX) * (kFp16BufScale + kFp32BufScale) + kHeadSpace;
  if (td->numCopyRow >= kAlignNumScale) {
    uint64_t maxRows = ubSize > totalFixedBytes ? (ubSize - totalFixedBytes) / totalRowBytes : 0;
    if (static_cast<uint64_t>(td->numCopyRow) > maxRows) {
      td->numCopyRow = static_cast<uint32_t>(maxRows / kAlignNumScale * kAlignNumScale);
    }
  }
}

// Can a whole-row tile of kAlignNumScale rows live in the UB? Sized exactly as
// the align kernel allocates: XType in x2 + int8 out + scale per row, plus both
// row temporaries. Used for both dtypes so the large path depends on the actual
// UB capacity instead of a hard-coded H limit.
bool WholeRowFits(const idq_tiling_detail::DynamicQuantTilingData *td, uint32_t ubSize, bool isFp32) {
  uint64_t rowBytes =
    static_cast<uint64_t>(kAlignNumScale) *
    (static_cast<uint64_t>(td->sizeX) * (isFp32 ? kCopyRowFp32Scale : kCopyRowScale) + kFp32RowExtraBytes);
  uint64_t tempBytes = static_cast<uint64_t>(td->sizeX) * (kFp16BufScale + kFp32BufScale);
  return rowBytes + tempBytes + kHeadSpace <= ubSize;
}

// Pick the column chunk width for the large path. Start from the 310P default
// (4096 fp16 / 2048 fp32) and shrink to the largest aligned width that still
// fits when the platform reports a smaller UB.
uint32_t LargeInnerLoopEle(uint32_t ubSize, uint32_t bytesPerEle, uint32_t limit) {
  uint64_t budget = ubSize > kAlignSize ? static_cast<uint64_t>(ubSize) - kAlignSize : 0;
  uint32_t ele = limit;
  if (static_cast<uint64_t>(ele) * bytesPerEle > budget) {
    ele = static_cast<uint32_t>(budget / bytesPerEle) / kAlignSize * kAlignSize;
  }
  return ele;
}

// Clamp numCopyRow to the per-core row count and set up the large path.
graphStatus CorrectNumCopyRow(idq_tiling_detail::DynamicQuantTilingData *td, uint64_t rows, uint32_t ubSize,
                              bool isFp32) {
  uint32_t perRowNum = CeilDiv(rows, td->coreNum);
  uint32_t alignRowNum = RoundUp(perRowNum, kAlignNumScale);

  td->alignType = kStatusUnalign310P;

  if (td->numCopyRow >= kAlignNumScale && perRowNum <= kAlignNumScale) {
    td->numCopyRow = kAlignNumScale;
  } else if (td->numCopyRow >= alignRowNum) {
    td->numCopyRow = alignRowNum;
  }
  bool isLarge = !WholeRowFits(td, ubSize, isFp32);
  if (isLarge) {
    td->numCopyRow = kAlignNumScale;
    td->innerLoopEle = isFp32 ? LargeInnerLoopEle(ubSize, kFp32LargeBytesPerEle, kFp32LargeInnerLoopEle)
                              : LargeInnerLoopEle(ubSize, kFp16LargeBytesPerEle, kFp16LargeInnerLoopEle);
    if (td->innerLoopEle < kAlignSize) {
      return GRAPH_FAILED;
    }
    td->innerLoopTimes = td->sizeH / td->innerLoopEle;
    td->innerLoopTail = td->sizeH % td->innerLoopEle;
  }

  if (td->sizeH % kAlignSize != 0 || td->numCopyRow < kAlignNumScale) {
    return GRAPH_FAILED;
  }
  td->sizeCopyRow = RoundUp(td->numCopyRow, kAlignNumScale);
  return GRAPH_SUCCESS;
}

// Split full tiles and the ragged tail over cores (upstream SetTilingData).
graphStatus SetTilingData(idq_tiling_detail::DynamicQuantTilingData *td, uint64_t rows) {
  uint32_t patchTotal = static_cast<uint32_t>(rows / td->numCopyRow);
  td->numLastTailRow = static_cast<uint32_t>(rows % td->numCopyRow);
  td->numTailTimes = patchTotal / td->coreNum;
  td->numHeadCore = patchTotal % td->coreNum;
  td->numTailCore = td->coreNum - td->numHeadCore;
  td->numHeadTimes = td->numTailTimes + 1;

  // innerLoopEle is only set on the large (column-split) path; it must not take
  // the align kernel even when sizeH <= 4096 (fp32 large starts around 3200).
  if (td->numLastTailRow == 0 && td->numCopyRow % kAlignNumScale == 0 && td->sizeH % kAlignSize == 0 &&
      td->innerLoopEle == 0) {
    td->alignType = kStatusAlign;
  }
  return GRAPH_SUCCESS;
}

// This operator targets Ascend310P (dav_m200) only, so the large bit follows
// the column-split decision above without an npu-arch check (whatever no longer
// fits eight whole rows in the UB, for either dtype).
uint64_t ComputeTilingKey(const idq_tiling_detail::DynamicQuantTilingData *td) {
  uint64_t key = kTilingKeyBase;
  if (td->alignType == kStatusAlign) {
    key += kTilingKeyAlign;
  } else if (td->alignType == kStatusUnalign310P) {
    key += kTilingKeyUnalignMode;
  }
  if (td->innerLoopEle > 0) {
    key += kTilingKeyLarge;
  }
  return key;
}

uint32_t InnerDynamicQuantTilingFunc(TilingContext *context) {
  if (context == nullptr) {
    return GRAPH_FAILED;
  }
  bool isFp32 = false;
  if (!CheckDtype(context, isFp32) || !CheckDstType(context)) {
    return GRAPH_FAILED;
  }
  uint32_t coreNum = 0;
  uint32_t ubSize = 0;
  if (!GetPlatformInfo(context, coreNum, ubSize)) {
    OP_LOGE(context->GetNodeName(), "InnerDynamicQuant: invalid platform (core num / UB size is zero)");
    return GRAPH_FAILED;
  }
  if (coreNum < kMinCoreNum) {
    coreNum = kMinCoreNum;
  }

  uint64_t rows = 0;
  uint32_t sizeH = 0;
  if (ParseShape(context, rows, sizeH) != GRAPH_SUCCESS) {
    OP_LOGE(context->GetNodeName(), "InnerDynamicQuant: static x shape with >=2 dims required");
    return GRAPH_FAILED;
  }

  auto td = context->GetTilingData<idq_tiling_detail::DynamicQuantTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  const size_t tilingSize = sizeof(idq_tiling_detail::DynamicQuantTilingData);
  if (memset_s(td, tilingSize, 0, tilingSize) != EOK) {
    OP_LOGE(context->GetNodeName(), "InnerDynamicQuant: failed to clear tiling data");
    return GRAPH_FAILED;
  }

  td->coreNum = coreNum;
  td->sizeH = sizeH;
  td->rowLen = sizeH;

  SetSuitNumCopyRow(td, ubSize, isFp32);
  if (CorrectNumCopyRow(td, rows, ubSize, isFp32) != GRAPH_SUCCESS) {
    OP_LOGE(context->GetNodeName(),
            "InnerDynamicQuant: unsupported shape rows=%lu sizeH=%u (sizeH must be a multiple of 32 and fit the "
            "UB-derived tile)",
            rows, sizeH);
    return GRAPH_FAILED;
  }
  if (SetTilingData(td, rows) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  context->SetBlockDim(td->coreNum);
  context->SetTilingKey(ComputeTilingKey(td));

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    // Mirror the built-in 310P tiling: no device workspace.
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_OPTILING(InnerDynamicQuant)
  .Tiling(InnerDynamicQuantTilingFunc, sizeof(idq_tiling_detail::DynamicQuantTilingData));
