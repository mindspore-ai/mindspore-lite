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

#ifndef FUSED_QK_NORM_ROPE_BSH_COMMON_H
#define FUSED_QK_NORM_ROPE_BSH_COMMON_H

#include <stdint.h>

// Shared layout contract of FusedQKNormRopeBSH between op_host and op_kernel.
// Both sides include this header through the CANN op_kernel include path, so
// the caps, the UB cost model and the overflow checks cannot drift apart.
#if defined(__CCE_AICORE__)
#define FUSED_QK_LAYOUT_QUALIFIER __aicore__
#else
#define FUSED_QK_LAYOUT_QUALIFIER
#endif

namespace fused_qk_layout {

// Head dim must be a power of two in [32, 128]: >=32 keeps every per-row copy
// and Brcb source 32B aligned (dav_m200 has no DataCopyPad); <=128 because the
// q|k concat tile needs G >= 2 group tiles (>= 2*span fp32 squares) resident
// in UB alongside the fp16 tiles, and G=2, d=256 already exceeds the 200KB
// budget at R=1 (207KB). Deploy shape d=128.
constexpr uint32_t kMinHeadDim = 32;
constexpr uint32_t kMaxHeadDim = 128;
// UB budget for all per-core buffers (same conservative cap as every other
// op in this repo; the only empirically proven envelope on this chip).
constexpr uint64_t kUbBudgetBytes = 200 * 1024;
// Flat vector ops (Cast/Mul/Add plain count form) run over the whole concat
// tile [rows*G*span] in one instruction each. Counter-mode masks are int32,
// but the largest count verified on this chip is 8192 (fused_qk_norm_rope
// deploy); keep 16384 as the absolute ceiling -- shapes that would exceed it
// fall back to a smaller row block.
constexpr uint64_t kMaxFlatCount = 16384;
// Row-block candidates: larger R amortizes the per-block rotary tables,
// interleave calls and chain phases over more rows.
constexpr uint32_t kRowBlockCandidates[] = {8, 4, 2, 1};
constexpr uint32_t kGroupHeads = 16;  // vnchwconv stream count
constexpr uint32_t kMinBlockDim = 1;
constexpr uint32_t kRopeHalves = 2;  // NeoX rotate-half split (cos/sin hold half a head)
// UB byte-cost terms for the fit check, mirroring the kernel's InitBuffer
// sizes (coefficients are bytes per unit of the dimension in the name).
constexpr uint64_t kTilesBytesPerGroupPerDim = 224;       // 3 fp16 + 2 fp32 concat tiles per (group, d)
constexpr uint64_t kRotTablesBytesPerDim = 64;            // per-row fp32 expanded cos/sin tables
constexpr uint64_t kCosSinBytesPerDim = 2;                // per-row fp16 cos/sin value bytes
constexpr uint64_t kRopeTmpBytesPerDim = 96;              // three fp32 rope temps per row
constexpr uint64_t kGammaStageBytesPerDim = 4;            // fp16 q/k gamma staging bytes
constexpr uint64_t kGammaExpandedBytesPerDim = 64;        // fp16 expanded q/k gamma tables
constexpr uint64_t kGammaConcatBytesPerGroupPerDim = 64;  // concat fp32 gamma table per (group, d)
constexpr uint64_t kUbSlackBytes = 512;                   // TBuf 32B-alignment slack

// Overflow-safe ceil division: `val + div - 1` would wrap near UINT64_MAX.
FUSED_QK_LAYOUT_QUALIFIER inline uint64_t CeilDiv64(uint64_t val, uint64_t div) {
  return div == 0 ? 0 : val / div + (val % div != 0);
}

FUSED_QK_LAYOUT_QUALIFIER inline bool IsPow2(uint32_t val) { return val != 0 && (val & (val - 1)) == 0; }

// Accumulate one shape dim into a uint64 product, rejecting dynamic (negative)
// dims and products that would wrap.
FUSED_QK_LAYOUT_QUALIFIER inline bool TryAccumulateDim(uint64_t &product, int64_t dim) {
  if (dim < 0) {
    return false;
  }
  const uint64_t dimU = static_cast<uint64_t>(dim);
  if (dimU != 0 && product > UINT64_MAX / dimU) {
    return false;
  }
  product *= dimU;
  return true;
}

// rowBlock * groups * span <= cap, evaluated with divisions so model fields
// (uint32) can never wrap the product before the comparison.
FUSED_QK_LAYOUT_QUALIFIER inline bool FlatCountFits(uint64_t rowBlock, uint64_t groups, uint64_t span, uint64_t cap) {
  if (rowBlock == 0 || groups == 0 || span == 0 || groups > cap / rowBlock) {
    return false;
  }
  const uint64_t rowGroups = rowBlock * groups;
  return rowGroups <= cap / span;
}

// UB footprint of one row of the concat layout [G*span] plus its rotary rows.
// span = 16*d (one head group tile); G = ceil(Hq/16) + ceil(Hkv/16) groups.
FUSED_QK_LAYOUT_QUALIFIER inline uint64_t PerRowBytes(uint64_t d, uint64_t g) {
  return kTilesBytesPerGroupPerDim * g * d + kRotTablesBytesPerDim * d + kCosSinBytesPerDim * d;
}

// Fixed per-core UB footprint: rope temps, gamma staging/expanded tables and
// the concat fp32 gamma table plus TBuf alignment slack.
FUSED_QK_LAYOUT_QUALIFIER inline uint64_t FixedBytes(uint64_t d, uint64_t g) {
  return kRopeTmpBytesPerDim * d + kGammaStageBytesPerDim * d + kGammaExpandedBytesPerDim * d +
         kGammaConcatBytesPerGroupPerDim * g * d + kUbSlackBytes;
}

// Total UB bytes of a [rowBlock, groups] layout, evaluated in uint64 so a
// malicious group count cannot wrap the budget comparison.
FUSED_QK_LAYOUT_QUALIFIER inline uint64_t ConcatUbBytes(uint64_t rowBlock, uint64_t groups, uint32_t d) {
  return rowBlock * PerRowBytes(d, groups) + FixedBytes(d, groups);
}

// Largest row block that fits the UB budget and keeps the flat concat-tile
// vector ops inside the verified counter-mode envelope; 0 when none fits.
FUSED_QK_LAYOUT_QUALIFIER inline uint32_t PickRowBlock(uint32_t d, uint32_t groups) {
  const uint64_t span = static_cast<uint64_t>(kGroupHeads) * d;
  const uint64_t perRow = PerRowBytes(d, groups);
  const uint64_t fixed = FixedBytes(d, groups);
  for (size_t i = 0; i < sizeof(kRowBlockCandidates) / sizeof(kRowBlockCandidates[0]); ++i) {
    const uint64_t cand = kRowBlockCandidates[i];
    if (cand * perRow + fixed <= kUbBudgetBytes && FlatCountFits(cand, groups, span, kMaxFlatCount)) {
      return static_cast<uint32_t>(cand);
    }
  }
  return 0;
}

// The kernel addresses slots with uint32 products of groups/span/rowBlock:
// reject shapes whose span-group count cannot be represented.
FUSED_QK_LAYOUT_QUALIFIER inline bool GroupsSpanFits(uint32_t groups, uint32_t d) {
  return static_cast<uint64_t>(groups) * kGroupHeads * d <= UINT32_MAX;
}

}  // namespace fused_qk_layout

#undef FUSED_QK_LAYOUT_QUALIFIER

#endif  // FUSED_QK_NORM_ROPE_BSH_COMMON_H
