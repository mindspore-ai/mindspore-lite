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
// InnerSwiGLUProj tiling (dev2): x1 [M,K] @ x2 [K,2N] -> y [M,N], fp16 NZ in/out.
//
// One "column pair" = baseN gate columns + baseN up columns.  The kernel packs the pair into
// a single Mmad of n = 2*baseN and keeps the whole-K B of the pair resident in L1, so the
// tiling only has to pick kL1 (L0 buffer budget), the L1 region split and the core count.
#include <cstdint>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/inner_swi_glu_proj_tiling_data.h"

namespace {
constexpr size_t kAttrBaseMIdx = 0;
constexpr size_t kAttrBaseNIdx = 1;
constexpr size_t kAttrDblBIdx = 2;
constexpr int64_t kDefaultBaseM = 128;
constexpr int64_t kDefaultBaseN = 128;
constexpr int64_t kFractal = 16;
constexpr int64_t kDefaultASlots = 4;
// Platform (Atlas 300I Duo): l1_size=1048576, l0_a_size=65536, l0_b_size=65536,
// l0_c_size=262144, ub_size=262144.  Keep 32 KB of L1 slack for allocator alignment.
constexpr int64_t kL1BudgetBytes = (1LL << 20) - (32LL << 10);
constexpr int64_t kL0ABudgetBytes = 64LL << 10;
constexpr int64_t kL0BBudgetBytes = 64LL << 10;
constexpr int64_t kL0CBudgetBytes = 256LL << 10;
constexpr int64_t kUbBudgetBytes = 256LL << 10;
constexpr int64_t kRank2D = 2;
constexpr int64_t kEvenFactor = 2;
constexpr int64_t kGateUpHalves = 2;
constexpr int64_t kHalfBytes = 2;
constexpr int64_t kFloatBytes = 4;
constexpr int64_t kDoubleBuffers = 2;
constexpr int64_t kKL1Large = 64;
constexpr int64_t kKL1Medium = 32;
constexpr int64_t kKL1Small = 16;
constexpr int64_t kBResMinChunks = 8;
constexpr int64_t kBTailChunks = 3;
constexpr int64_t kPrefetchBoxesPerTile = 2;
constexpr int64_t kMaxMmadN = 512;
constexpr int64_t kUint16Max = 65535;
constexpr int64_t kUint32Max = 0xFFFFFFFFLL;
// wf/uf: 2 buffers x 2 halves x 4B = 16B; sf: 4B; gh/uh: 2 x 2B = 4B; yh: 2 halves x 2B = 4B.
constexpr int64_t kUbBytesPerElem =
  kDoubleBuffers * kGateUpHalves * kFloatBytes + kFloatBytes + kDoubleBuffers * kHalfBytes + kGateUpHalves * kHalfBytes;

struct TilingPlan {
  int64_t m{0};
  int64_t k{0};
  int64_t n{0};
  int64_t baseM{0};
  int64_t baseN{0};
  int64_t kL1{0};
  int64_t nChunk{0};
  int64_t nf{0};
  int64_t aSlots{0};
  int64_t mTiles{0};
  int64_t nTiles{0};
  int64_t bRes{0};
  int64_t bTail{0};
  int64_t coreNum{1};
  bool dblB{false};
};

bool ReadDim2(const gert::StorageShape *shape, int64_t &d0, int64_t &d1) {
  if (shape == nullptr || shape->GetOriginShape().GetDimNum() != kRank2D) {
    return false;
  }
  d0 = shape->GetOriginShape().GetDim(0);
  d1 = shape->GetOriginShape().GetDim(1);
  return d0 > 0 && d1 > 0;
}

int64_t ReadIntAttr(const gert::RuntimeAttrs *attrs, size_t idx, int64_t defVal) {
  const int64_t *p = (attrs == nullptr) ? nullptr : attrs->GetAttrPointer<int64_t>(idx);
  return (p != nullptr && *p > 0) ? *p : defVal;
}

// x1 [M,K], x2 [K,2N] -> plan.m / plan.k / plan.n = N.
bool ReadInputShapes(gert::TilingContext *context, TilingPlan &plan) {
  auto x1Shape = context->GetInputShape(0);
  auto x2Shape = context->GetInputShape(1);
  if (x1Shape == nullptr || x2Shape == nullptr) {
    return false;
  }
  int64_t k2 = 0;
  int64_t n2 = 0;
  if (!ReadDim2(x1Shape, plan.m, plan.k) || !ReadDim2(x2Shape, k2, n2)) {
    return false;
  }
  if (plan.k != k2 || (n2 % kEvenFactor) != 0) {
    return false;
  }
  plan.n = n2 / kEvenFactor;
  return true;
}

// baseM/baseN from the optional attrs, rounded down to whole fractals.
bool NormalizeBlockSizes(const gert::RuntimeAttrs *attrs, TilingPlan &plan) {
  int64_t baseM = ReadIntAttr(attrs, kAttrBaseMIdx, kDefaultBaseM);
  int64_t baseN = ReadIntAttr(attrs, kAttrBaseNIdx, kDefaultBaseN);
  baseM = (baseM / kFractal) * kFractal;
  baseN = (baseN / kFractal) * kFractal;
  // The epilogue splits the gate half in two, so baseN must stay even in n-fractals.
  if (baseM < kFractal || baseN < kGateUpHalves * kFractal || (baseN % (kGateUpHalves * kFractal)) != 0) {
    return false;
  }
  if ((plan.m % baseM) != 0 || (plan.n % baseN) != 0) {
    return false;  // v1 supports exact tiling only (1280x1024 @ 1024x6144)
  }
  plan.baseM = baseM;
  plan.baseN = baseN;
  return true;
}

// kL1: the largest of 64/32/16 that divides K.  kL1=64 is what makes the L0A/L0B ping-pong
// fit (2 * kL1*baseM*2 = 32 KB, 2 * kL1*2*baseN*2 = 64 KB at baseN=128).
int64_t PickKL1(int64_t k) {
  if ((k % kKL1Large) == 0) {
    return kKL1Large;
  }
  if ((k % kKL1Medium) == 0) {
    return kKL1Medium;
  }
  if ((k % kKL1Small) == 0) {
    return kKL1Small;
  }
  return 0;
}

int64_t PickASlots(int64_t nChunk) {
  int64_t aSlots = kDefaultASlots;
  if (aSlots > nChunk) {
    aSlots = nChunk;
  }
  if (aSlots < 1) {
    aSlots = 1;
  }
  return aSlots;
}

// dblB: split the resident B into (nChunk-bTail) resident boxes + bTail boxes reloaded per
// tile, freeing L1 for a second resident region that the next column is prefetched into.
void PlanBRegions(const gert::RuntimeAttrs *attrs, TilingPlan &plan) {
  plan.dblB = ReadIntAttr(attrs, kAttrDblBIdx, 0) != 0;
  plan.bTail = 0;
  if (plan.dblB) {
    // The whole resident part must be prefetchable during the other tiles of a column:
    // 2 boxes/tile over (mTiles-1) tiles.  Otherwise a column would start with an incomplete
    // region, so fall back to the single-region path.
    plan.bTail = (plan.nChunk >= kBResMinChunks) ? kBTailChunks : 0;
    if (plan.bTail == 0 || (plan.mTiles - 1) * kPrefetchBoxesPerTile < (plan.nChunk - plan.bTail)) {
      plan.dblB = false;
      plan.bTail = 0;
    }
  }
  plan.bRes = plan.nChunk - plan.bTail;
}

// Resource checks (bytes) and the Mmad n-register limit.
bool CheckResources(const TilingPlan &plan) {
  const int64_t chunkBytes = plan.nf * plan.kL1 * kFractal * kHalfBytes;  // one B chunk box: 32 KB at defaults
  const int64_t aL1Bytes = plan.aSlots * plan.kL1 * plan.baseM * kHalfBytes;
  const int64_t bRegions = plan.dblB ? kDoubleBuffers : 1;
  const int64_t bL1Bytes = bRegions * plan.bRes * chunkBytes + plan.bTail * chunkBytes;
  const int64_t l0aBytes = kDoubleBuffers * plan.kL1 * plan.baseM * kHalfBytes;
  const int64_t l0bBytes = kDoubleBuffers * chunkBytes;
  const int64_t l0cBytes = kDoubleBuffers * plan.baseM * plan.nf * kFractal * kFloatBytes;
  const int64_t elemsH = (plan.baseN / kFractal / kGateUpHalves) * (plan.baseM / kFractal) * kFractal * kFractal;
  const int64_t ubBytes = elemsH * kUbBytesPerElem;
  if (aL1Bytes + bL1Bytes > kL1BudgetBytes || l0aBytes > kL0ABudgetBytes || l0bBytes > kL0BBudgetBytes ||
      l0cBytes > kL0CBudgetBytes || ubBytes > kUbBudgetBytes) {
    return false;
  }
  // Mmad n must fit the L0C tile and the n register (baseN<=256 gives n<=512).
  return plan.nf * kFractal <= kMaxMmadN;
}

bool FitsUint16(int64_t value) { return value >= 0 && value <= kUint16Max; }

// The kernel narrows the CopyChunkA/FillBChunk/LoadTail/StoreY parameters and the Mmad
// dimensions to uint16. Reject shapes whose block counts, block lengths or 32B-unit strides
// would silently wrap in DataCopyParams/MmadParams.
bool CheckKernelNarrowing(const TilingPlan &plan) {
  if (plan.m > kUint32Max || plan.k > kUint32Max || plan.n > kUint32Max) {
    return false;
  }
  const int64_t m1 = plan.baseM / kFractal;
  const int64_t mFracAll = plan.m / kFractal;
  const int64_t kf = plan.kL1 / kFractal;
  const int64_t kfAll = plan.k / kFractal;
  const int64_t bStride = plan.bRes * kf;
  const int64_t tStride = plan.bTail * kf;
  if (!FitsUint16(plan.baseM) || !FitsUint16(plan.kL1) || !FitsUint16(plan.nf * kFractal) ||
      !FitsUint16(plan.baseN / kFractal) || !FitsUint16(plan.baseN / kFractal / kGateUpHalves) ||
      !FitsUint16(m1 * kFractal) || !FitsUint16(kf * kFractal) || !FitsUint16((mFracAll - m1) * kFractal) ||
      !FitsUint16((kfAll - kf) * kFractal) || !FitsUint16((bStride - kf) * kFractal)) {
    return false;
  }
  return plan.bTail == 0 || FitsUint16((tStride - kf) * kFractal);
}

int64_t PickCoreNum(gert::TilingContext *context, int64_t nTiles) {
  int64_t coreNum = 1;
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const int32_t aicNum = platform.GetCoreNumAic();
  if (aicNum > 0) {
    coreNum = aicNum;
  }
  if (coreNum > nTiles) {
    coreNum = nTiles;
  }
  if (coreNum < 1) {
    coreNum = 1;
  }
  return coreNum;
}

void WriteTilingData(const TilingPlan &plan, inner_swiglu_proj_tiling::InnerSwiGLUProjTilingData *tiling) {
  tiling->m = static_cast<uint32_t>(plan.m);
  tiling->k = static_cast<uint32_t>(plan.k);
  tiling->n = static_cast<uint32_t>(plan.n);
  tiling->baseM = static_cast<uint32_t>(plan.baseM);
  tiling->baseN = static_cast<uint32_t>(plan.baseN);
  tiling->kL1 = static_cast<uint32_t>(plan.kL1);
  tiling->mTiles = static_cast<uint32_t>(plan.mTiles);
  tiling->nTiles = static_cast<uint32_t>(plan.nTiles);
  tiling->coreNum = static_cast<uint32_t>(plan.coreNum);
  tiling->nf = static_cast<uint32_t>(plan.nf);
  tiling->bResChunks = static_cast<uint32_t>(plan.bRes);
  tiling->bTailChunks = static_cast<uint32_t>(plan.bTail);
  tiling->dblB = plan.dblB ? 1U : 0U;
  tiling->aSlots = static_cast<uint32_t>(plan.aSlots);
  tiling->reserved0 = 0;
  tiling->reserved1 = 0;
}

uint32_t InnerSwiGLUProjTilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto *tiling = context->GetTilingData<inner_swiglu_proj_tiling::InnerSwiGLUProjTilingData>();
  TilingPlan plan;
  if (tiling == nullptr || !ReadInputShapes(context, plan)) {
    return ge::GRAPH_FAILED;
  }
  if ((plan.m % kFractal) != 0 || (plan.k % kFractal) != 0 || (plan.n % kFractal) != 0) {
    return ge::GRAPH_FAILED;
  }
  const gert::RuntimeAttrs *attrs = context->GetAttrs();
  if (!NormalizeBlockSizes(attrs, plan)) {
    return ge::GRAPH_FAILED;
  }
  plan.kL1 = PickKL1(plan.k);
  if (plan.kL1 == 0) {
    return ge::GRAPH_FAILED;
  }
  plan.nChunk = plan.k / plan.kL1;
  plan.nf = kGateUpHalves * plan.baseN / kFractal;
  plan.aSlots = PickASlots(plan.nChunk);
  plan.mTiles = plan.m / plan.baseM;
  PlanBRegions(attrs, plan);
  if (!CheckResources(plan) || !CheckKernelNarrowing(plan)) {
    return ge::GRAPH_FAILED;
  }
  plan.nTiles = plan.n / plan.baseN;
  plan.coreNum = PickCoreNum(context, plan.nTiles);
  WriteTilingData(plan, tiling);
  context->SetBlockDim(static_cast<uint32_t>(plan.coreNum));
  size_t *workspace = context->GetWorkspaceSizes(1);
  if (workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace

// The registration macro must stay at global scope. Do not add `static` here:
// IMPL_OP already declares a translation-unit-local registration object, and an
// extra storage class conflicts with the macro's own specifier
// ("conflicting specifiers in declaration of op_impl_register_...").
IMPL_OP(InnerSwiGLUProj).Tiling(InnerSwiGLUProjTilingFunc, sizeof(inner_swiglu_proj_tiling::InnerSwiGLUProjTilingData));
