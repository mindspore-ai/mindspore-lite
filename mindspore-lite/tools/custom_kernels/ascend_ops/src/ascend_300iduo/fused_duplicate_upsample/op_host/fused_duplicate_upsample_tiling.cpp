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

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "fused_duplicate_upsample_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
constexpr uint32_t kXInput = 0;
constexpr uint32_t kUbBudgetBytes = 240 * 1024;
constexpr size_t kAttrOh = 0;
constexpr size_t kAttrOw = 1;
constexpr size_t kAttrLh = 2;
constexpr size_t kAttrLw = 3;
constexpr size_t kAttrMode = 4;
constexpr int64_t kModePlain = 0;
constexpr int64_t kModeSel = 1;
constexpr int64_t kModeHalf = 2;
// TransDataTo5HD on dav_m200/m200-class hardware corrupts the UB output when
// the 16x16 transpose repeat count is 1 (uninitialised, non-deterministic
// lanes).  Pad the transposed pixel row to at least two tiles (32 pixels) so
// repeatTimes >= 2 for every accepted width; the padded lanes are never
// copied to the output.
constexpr uint64_t kMinTransPixPad = 32;
// Storage layout dims/geometry: NCHW rank 4, NC1HWC0 rank 5 with C0 = 16.
constexpr size_t kRankNchw = 4;
constexpr size_t kRankNc1hwc0 = 5;
constexpr size_t kDimH = 2;
constexpr size_t kDimW = 3;
constexpr size_t kDimC0 = 4;
constexpr uint64_t kChannelLanes = 16;
constexpr uint64_t kHalfChannelDiv = 2;

template <typename T>
const T *AttrPtr(const RuntimeAttrs *attrs, size_t index) {
  if (attrs == nullptr || index >= attrs->GetAttrNum()) {
    return nullptr;
  }
  return attrs->GetAttrPointer<T>(index);
}

// cppcheck-suppress constParameterPointer
bool GetPlatformInfo(TilingContext *context, uint32_t &aivNum) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  aivNum = platform.GetCoreNumAiv();
  if (aivNum == 0) {
    aivNum = platform.GetCoreNum();
  }
  return aivNum > 0;
}

// #lizard forgives
uint32_t FusedDuplicateUpsampleTilingFunc(TilingContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  if (xShape == nullptr) {
    return GRAPH_FAILED;
  }
  uint32_t aivNum = 0;
  if (!GetPlatformInfo(context, aivNum)) {
    return GRAPH_FAILED;
  }
  auto xStorage = xShape->GetStorageShape();
  size_t dimNum = xStorage.GetDimNum();
  uint64_t n = 1;
  uint64_t c1 = 0;
  uint64_t h = 0;
  uint64_t w = 0;
  if (dimNum == kRankNc1hwc0) {
    // NC1HWC0 storage: [N, C1, H, W, 16]
    if (xStorage.GetDim(kDimC0) != kChannelLanes) {
      return GRAPH_FAILED;
    }
    n = static_cast<uint64_t>(xStorage.GetDim(0));
    c1 = static_cast<uint64_t>(xStorage.GetDim(1));
    h = static_cast<uint64_t>(xStorage.GetDim(kDimH));
    w = static_cast<uint64_t>(xStorage.GetDim(kDimW));
  } else if (dimNum == kRankNchw) {
    // Logical NCHW fallback: [N, C, H, W]
    n = static_cast<uint64_t>(xStorage.GetDim(0));
    uint64_t c = static_cast<uint64_t>(xStorage.GetDim(1));
    if (c % kChannelLanes != 0) {
      return GRAPH_FAILED;
    }
    c1 = c / kChannelLanes;
    h = static_cast<uint64_t>(xStorage.GetDim(kDimH));
    w = static_cast<uint64_t>(xStorage.GetDim(kDimW));
  } else {
    return GRAPH_FAILED;
  }
  if (n == 0 || c1 == 0 || h == 0 || w == 0) {
    return GRAPH_FAILED;
  }
  const RuntimeAttrs *attrs = context->GetAttrs();
  const int64_t *ohPtr = AttrPtr<int64_t>(attrs, kAttrOh);
  const int64_t *owPtr = AttrPtr<int64_t>(attrs, kAttrOw);
  const int64_t *lhPtr = AttrPtr<int64_t>(attrs, kAttrLh);
  const int64_t *lwPtr = AttrPtr<int64_t>(attrs, kAttrLw);
  const int64_t *modePtr = AttrPtr<int64_t>(attrs, kAttrMode);
  const int64_t mode = (modePtr == nullptr) ? kModePlain : *modePtr;
  if (mode != kModePlain && mode != kModeSel && mode != kModeHalf) {
    return GRAPH_FAILED;
  }
  if (mode != kModePlain && (c1 % kHalfChannelDiv != 0)) {
    return GRAPH_FAILED;
  }
  int64_t oh = (ohPtr == nullptr) ? 0 : *ohPtr;
  int64_t ow = (owPtr == nullptr) ? 0 : *owPtr;
  int64_t lh = (lhPtr == nullptr) ? 0 : *lhPtr;
  int64_t lw = (lwPtr == nullptr) ? 0 : *lwPtr;
  if (lh == 0) {
    lh = static_cast<int64_t>(h);
  }
  if (lw == 0) {
    lw = static_cast<int64_t>(w);
  }
  if (oh < 0 || ow < 0 || lh <= 0 || lw <= 0 || static_cast<uint64_t>(oh) + static_cast<uint64_t>(lh) > h ||
      static_cast<uint64_t>(ow) + static_cast<uint64_t>(lw) > w) {
    return GRAPH_FAILED;
  }
  const uint64_t srcH = h;
  const uint64_t srcW = w;
  h = static_cast<uint64_t>(lh);
  w = static_cast<uint64_t>(lw);
  // mode 0 keeps all NC1 planes; mode 1/2 fold each channel pair into a
  // single output NC1 block, so the output plane count is halved.
  const uint64_t c1Out = (mode == kModePlain) ? c1 : (c1 / 2);
  const uint64_t tasks = n * c1Out * h;
  if (tasks == 0 || tasks > 0xFFFFFFFFULL || n > 0xFFFFFFFFULL || c1 > 0xFFFFFFFFULL || c1Out > 0xFFFFFFFFULL) {
    return GRAPH_FAILED;
  }
  uint64_t ubNeed = 0;
  if (mode == kModePlain) {
    // The output row DataCopy uses 16-bit block lengths.
    if (w > 0xFFFF) {
      return GRAPH_FAILED;
    }
    // Double-buffered expanded output row: 2 * (2w * 16 half).
    ubNeed = 2ULL * (2ULL * w * 16ULL) * 2ULL;
  } else {
    // UB: x double (2 rows/slot) + y double (sel: 1 row/slot,
    // half: 2 rows/slot) + T(A)/T(B), all padded to a 16-pixel multiple
    // (TransDataTo5HD tiles) and at least kMinTransPixPad pixels.
    uint64_t nPixPad = ((2ULL * w + 15ULL) / 16ULL) * 16ULL;
    if (nPixPad < kMinTransPixPad) {
      nPixPad = kMinTransPixPad;
    }
    if (nPixPad / 16ULL > 255ULL) {
      return GRAPH_FAILED;
    }
    const uint64_t rowPadElems = nPixPad * 16ULL;
    const uint64_t ubRows = (mode == kModeSel) ? 8ULL : 10ULL;
    ubNeed = ubRows * rowPadElems * 2ULL;
  }
  if (ubNeed > kUbBudgetBytes) {
    return GRAPH_FAILED;
  }
  uint32_t blockDim = (tasks < aivNum) ? static_cast<uint32_t>(tasks) : aivNum;
  if (blockDim == 0) {
    blockDim = 1;
  }
  auto td = context->GetTilingData<tiling_detail::FusedDuplicateUpsampleTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  td->coreNum = blockDim;
  td->mode = static_cast<uint32_t>(mode);
  td->n = static_cast<uint32_t>(n);
  td->c1In = static_cast<uint32_t>(c1);
  td->c1Out = static_cast<uint32_t>(c1Out);
  td->h = static_cast<uint32_t>(h);
  td->w = static_cast<uint32_t>(w);
  td->tasks = static_cast<uint32_t>(tasks);
  td->srcH = static_cast<uint32_t>(srcH);
  td->srcW = static_cast<uint32_t>(srcW);
  td->oh = static_cast<uint32_t>(oh);
  td->ow = static_cast<uint32_t>(ow);
  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);
  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_OPTILING(FusedDuplicateUpsample)
  .Tiling(FusedDuplicateUpsampleTilingFunc, sizeof(tiling_detail::FusedDuplicateUpsampleTilingData));
