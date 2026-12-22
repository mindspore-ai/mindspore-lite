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
#include "fused_rms_norm_silu_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
constexpr uint32_t kXInput = 0;
constexpr uint32_t kGammaInput = 1;
constexpr uint32_t kUbBudgetBytes = 240 * 1024;
constexpr uint32_t kUbMarginBytes = 4 * 1024;
constexpr uint32_t kUbSlackBytes = 2048;
constexpr uint64_t kDoubleBufSlots = 2;
constexpr uint64_t kFp32Bytes = 4;
constexpr uint64_t kHalfBytes = 2;
constexpr uint64_t kFp32Tiles = 3;
constexpr uint64_t kHalfTiles = 2;
constexpr uint64_t kGammaBlockElems = 128;
constexpr size_t kRankNchw = 4;
constexpr size_t kRankNc1hwc0 = 5;
constexpr size_t kDimH = 2;
constexpr size_t kDimW = 3;
constexpr size_t kDimC0 = 4;
constexpr uint64_t kChannelLanes = 16;

uint32_t CeilDiv(uint64_t val, uint64_t d) { return static_cast<uint32_t>((val + d - 1) / d); }

// cppcheck-suppress constParameterPointer
bool GetPlatformInfo(TilingContext *context, uint32_t &aivNum, uint64_t &ubBytes) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  aivNum = platform.GetCoreNumAiv();
  if (aivNum == 0) {
    aivNum = platform.GetCoreNum();
  }
  ubBytes = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
  return aivNum > 0 && ubBytes > 0;
}

// UB bytes mirror of the kernel InitBuffer layout.
uint64_t UbBytes(uint32_t c1, uint32_t c, uint32_t pc, bool doubleBuf) {
  uint64_t elems = static_cast<uint64_t>(pc) * kChannelLanes;
  uint64_t bytes = 0;
  bytes += (doubleBuf ? kDoubleBufSlots : 1ULL) * static_cast<uint64_t>(c1) * elems * kHalfBytes;  // xH half
  bytes += elems * kFp32Bytes * kFp32Tiles;                            // xF, acc, onesF fp32
  bytes += elems * kHalfBytes * kHalfTiles;                            // sigH, denomTileH half
  bytes += static_cast<uint64_t>(pc) * kFp32Bytes;                     // sumRow fp32
  bytes += static_cast<uint64_t>(pc) * kHalfBytes;                     // denomH half
  bytes += static_cast<uint64_t>(c) * kHalfBytes;                      // gammaH half
  bytes += static_cast<uint64_t>(c1) * kGammaBlockElems * kHalfBytes;  // gammaBlockH half
  bytes += kUbSlackBytes;
  return bytes;
}

// #lizard forgives
uint32_t FusedRmsNormSiluTilingFunc(TilingContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  auto gammaShape = context->GetInputShape(kGammaInput);
  if (xShape == nullptr || gammaShape == nullptr) {
    return GRAPH_FAILED;
  }
  uint32_t aivNum = 0;
  uint64_t ubBytes = 0;
  if (!GetPlatformInfo(context, aivNum, ubBytes)) {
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
  if (n != 1 || c1 == 0 || h == 0 || w == 0) {
    return GRAPH_FAILED;
  }
  uint64_t c = c1 * kChannelLanes;
  auto gammaStorage = gammaShape->GetStorageShape();
  if (gammaStorage.GetDimNum() != 1 || static_cast<uint64_t>(gammaStorage.GetDim(0)) != c) {
    return GRAPH_FAILED;
  }
  uint64_t pixels = h * w;
  if (pixels == 0 || pixels > 0xFFFFFFFFULL || c1 > 0xFFFFFFFFULL) {
    return GRAPH_FAILED;
  }
  uint64_t usable = (ubBytes > kUbMarginBytes) ? ubBytes - kUbMarginBytes : 0;
  if (usable > kUbBudgetBytes) {
    usable = kUbBudgetBytes;
  }
  // All candidates are multiples of 8 (Brcb handles 8 pixels per repeat).
  // Tail chunks are supported by the kernel, so pc no longer has to divide
  // pixels.  Pick the largest double-buffered pc that fits UB; for small
  // tensors also try to keep enough chunks to feed the AIV cores.
  const uint32_t candidates[] = {256, 224, 200, 160, 144, 128, 112, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16};
  uint32_t pc = 0;
  uint32_t doubleBuf = 0;
  uint32_t fallbackPc = 0;
  for (uint32_t cand : candidates) {
    if (UbBytes(static_cast<uint32_t>(c1), static_cast<uint32_t>(c), cand, true) <= usable) {
      if (pc == 0) {
        pc = cand;
        doubleBuf = 1;
      }
      // Prefer a pc that yields at least one chunk per core when possible.
      if (CeilDiv(pixels, cand) >= aivNum) {
        pc = cand;
        break;
      }
    }
    if (fallbackPc == 0 && UbBytes(static_cast<uint32_t>(c1), static_cast<uint32_t>(c), cand, false) <= usable) {
      fallbackPc = cand;
    }
  }
  if (pc == 0) {
    pc = fallbackPc;
    doubleBuf = 0;
  }
  if (pc == 0) {
    return GRAPH_FAILED;
  }
  uint32_t totalChunks = CeilDiv(pixels, pc);
  uint32_t blockDim = (totalChunks < aivNum) ? totalChunks : aivNum;
  if (blockDim == 0) {
    blockDim = 1;
  }
  auto td = context->GetTilingData<tiling_detail::FusedRmsNormSiluTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  td->coreNum = blockDim;
  td->c1 = static_cast<uint32_t>(c1);
  td->pixels = static_cast<uint32_t>(pixels);
  td->pc = pc;
  td->reserved0 = doubleBuf;
  td->reserved1 = 0;
  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);
  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_OPTILING(FusedRmsNormSilu)
  .Tiling(FusedRmsNormSiluTilingFunc, sizeof(tiling_detail::FusedRmsNormSiluTilingData));
