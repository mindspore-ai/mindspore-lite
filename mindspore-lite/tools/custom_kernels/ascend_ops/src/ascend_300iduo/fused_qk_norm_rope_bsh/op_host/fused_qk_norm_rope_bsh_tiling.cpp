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
#include "fused_qk_norm_rope_bsh_common.h"  // NOLINT(build/include_subdir)
#include "fused_qk_norm_rope_bsh_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;               // NOLINT(build/namespaces)
using namespace gert;             // NOLINT(build/namespaces)
using namespace fused_qk_layout;  // NOLINT(build/namespaces)

namespace {
// Input indices of FusedQKNormRopeBSH (see fused_qk_norm_rope_bsh.cpp).
constexpr uint32_t kQInput = 0;
constexpr uint32_t kKInput = 1;
constexpr uint32_t kGammaQInput = 2;
constexpr uint32_t kGammaKInput = 3;
constexpr uint32_t kCosInput = 4;
constexpr uint32_t kSinInput = 5;

constexpr float kDefaultEpsilon = 1e-6;

// Overflow-safe ceil division: `val + div - 1` would wrap for val near
// UINT32_MAX (reachable through m), silently yielding a zero block count.
uint32_t CeilDiv(uint32_t val, uint32_t div) { return static_cast<uint32_t>(CeilDiv64(val, div)); }

// Fully qualified: with both `using namespace ge` and `using namespace gert`
// open, an unqualified `Shape` is ambiguous (ge::Shape vs gert::Shape).
// Products of model-controlled dims are accumulated in uint64 with an explicit
// overflow check: a wrapped element count could otherwise match a bogus
// cross-input contract in ParseKvShape.
bool TryNumel(const gert::Shape *shape, uint64_t &total) {
  if (shape == nullptr) {
    return false;
  }
  uint64_t product = 1;
  for (size_t i = 0; i < shape->GetDimNum(); ++i) {
    if (!TryAccumulateDim(product, shape->GetDim(i))) {
      return false;
    }
  }
  total = product;
  return true;
}

bool GetPlatformInfo(const TilingContext *context, uint32_t &aivNum) {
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

void ParseEpsilon(const TilingContext *context, float &epsilon) {
  epsilon = kDefaultEpsilon;
  auto attrs = context->GetAttrs();
  if (attrs == nullptr || attrs->GetAttrNum() == 0) {
    return;
  }
  const float *epsPtr = attrs->GetAttrPointer<float>(0);
  if (epsPtr != nullptr) {
    epsilon = *epsPtr;
  }
}

// Input shape handles of FusedQKNormRopeBSH (see fused_qk_norm_rope_bsh.cpp).
struct OpInputs {
  const gert::StorageShape *q = nullptr;
  const gert::StorageShape *k = nullptr;
  const gert::StorageShape *gammaQ = nullptr;
  const gert::StorageShape *gammaK = nullptr;
  const gert::StorageShape *cos = nullptr;
  const gert::StorageShape *sin = nullptr;
};

// Shape values derived from the inputs and validated against each other.
struct ShapeInfo {
  uint32_t d = 0;    // head dim (from gamma_q)
  uint32_t m = 0;    // flattened leading dims of q
  uint32_t hq = 0;   // q head count
  uint32_t hkv = 0;  // kv head count
};

bool CollectInputs(const TilingContext *context, OpInputs &in) {
  in.q = context->GetInputShape(kQInput);
  in.k = context->GetInputShape(kKInput);
  in.gammaQ = context->GetInputShape(kGammaQInput);
  in.gammaK = context->GetInputShape(kGammaKInput);
  in.cos = context->GetInputShape(kCosInput);
  in.sin = context->GetInputShape(kSinInput);
  return in.q != nullptr && in.k != nullptr && in.gammaQ != nullptr && in.gammaK != nullptr && in.cos != nullptr &&
         in.sin != nullptr;
}

// D must come from gamma_q and agree with gamma_k.
bool ParseHeadDim(const OpInputs &in, ShapeInfo &si) {
  const auto &gammaQStorage = in.gammaQ->GetStorageShape();
  if (gammaQStorage.GetDimNum() != 1) {
    return false;
  }
  // Bound the raw int64 dim BEFORE narrowing: casting first would let a dim
  // such as 2^32 + 64 truncate to 64 and pass every downstream check.
  const int64_t gammaQDim = gammaQStorage.GetDim(0);
  if (gammaQDim < static_cast<int64_t>(kMinHeadDim) || gammaQDim > static_cast<int64_t>(kMaxHeadDim)) {
    return false;
  }
  si.d = static_cast<uint32_t>(gammaQDim);
  if (!IsPow2(si.d)) {
    return false;
  }
  const auto &gammaKStorage = in.gammaK->GetStorageShape();
  if (gammaKStorage.GetDimNum() != 1 || gammaKStorage.GetDim(0) != gammaQDim) {
    return false;
  }
  return true;
}

// q [M..., Hq*D]: flatten leading dims into m; D from gamma_q. Every dim must
// be a concrete positive value and both the last dim and the flattened
// leading product must fit their uint32 tiling fields -- a negative (dynamic)
// dim or an overflowing product is refused here, never narrowed silently.
bool ParseQShape(const OpInputs &in, ShapeInfo &si) {
  const auto &qStorage = in.q->GetStorageShape();
  const size_t qDimNum = qStorage.GetDimNum();
  if (qDimNum == 0) {
    return false;
  }
  const int64_t qLast = qStorage.GetDim(qDimNum - 1);
  if (qLast <= 0 || qLast % si.d != 0 || static_cast<uint64_t>(qLast) > UINT32_MAX) {
    return false;
  }
  si.hq = static_cast<uint32_t>(qLast) / si.d;
  uint64_t m = 1;
  for (size_t i = 0; i + 1 < qDimNum; ++i) {
    const int64_t dim = qStorage.GetDim(i);
    if (dim <= 0) {
      return false;
    }
    const uint64_t dimU = static_cast<uint64_t>(dim);
    if (m > UINT64_MAX / dimU) {
      return false;
    }
    m *= dimU;
    if (m > UINT32_MAX) {
      return false;
    }
  }
  si.m = static_cast<uint32_t>(m);
  return si.m != 0 && si.hq != 0;
}

// k [M..., Hkv*D]; cos/sin [M..., D/2]. Cross-check flattened sizes so a
// mismatched M fails here instead of reading out of bounds in the kernel.
bool ParseKvShape(const OpInputs &in, ShapeInfo &si) {
  const auto &kStorage = in.k->GetStorageShape();
  if (kStorage.GetDimNum() == 0) {
    return false;
  }
  const int64_t kLast = kStorage.GetDim(kStorage.GetDimNum() - 1);
  if (kLast <= 0 || kLast % si.d != 0 || static_cast<uint64_t>(kLast) > UINT32_MAX) {
    return false;
  }
  si.hkv = static_cast<uint32_t>(kLast) / si.d;
  if (si.hkv == 0) {
    return false;
  }
  const uint64_t m = si.m;
  const uint64_t ropeNumel = m * (si.d / kRopeHalves);
  const uint64_t expectedKNumel = m * (static_cast<uint64_t>(si.hkv) * si.d);
  uint64_t kNumel = 0;
  uint64_t cosNumel = 0;
  uint64_t sinNumel = 0;
  if (!TryNumel(&kStorage, kNumel) || !TryNumel(&(in.cos->GetStorageShape()), cosNumel) ||
      !TryNumel(&(in.sin->GetStorageShape()), sinNumel)) {
    return false;
  }
  return kNumel == expectedKNumel && cosNumel == ropeNumel && sinNumel == ropeNumel;
}

// Publish the validated plan: the tiling block the kernel reads, the launch
// geometry and the (empty) workspace.
bool WriteTiling(TilingContext *context, const ShapeInfo &si, uint32_t rowBlock, uint32_t blockDim, float epsilon) {
  auto td = context->GetTilingData<fused_tiling_detail::FusedQKNormRopeBSHTilingData>();
  if (td == nullptr) {
    return false;
  }
  td->coreNum = blockDim;
  td->m = si.m;
  td->hq = si.hq;
  td->hkv = si.hkv;
  td->d = si.d;
  td->rowBlock = rowBlock;
  td->epsilon = epsilon;
  td->invD = 1.0f / static_cast<float>(si.d);
  td->reserved0 = 0;
  td->reserved1 = 0;

  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    // No device workspace: all staging lives in UB.
    ws[0] = 0;
  }
  return true;
}

uint32_t FusedQKNormRopeBSHTilingFunc(TilingContext *context) {
  OpInputs in;
  if (!CollectInputs(context, in)) {
    return GRAPH_FAILED;
  }
  uint32_t aivNum = 0;
  if (!GetPlatformInfo(context, aivNum)) {
    return GRAPH_FAILED;
  }
  ShapeInfo si;
  if (!ParseHeadDim(in, si) || !ParseQShape(in, si) || !ParseKvShape(in, si)) {
    return GRAPH_FAILED;
  }

  float epsilon = kDefaultEpsilon;
  ParseEpsilon(context, epsilon);

  const uint32_t qGroups = CeilDiv(si.hq, kGroupHeads);
  const uint32_t kGroups = CeilDiv(si.hkv, kGroupHeads);
  const uint64_t groups64 = static_cast<uint64_t>(qGroups) + kGroups;
  if (qGroups == 0 || kGroups == 0 || groups64 > UINT32_MAX) {
    return GRAPH_FAILED;
  }
  const uint32_t groups = static_cast<uint32_t>(groups64);
  // The kernel addresses slots with uint32 products of groups/span/rowBlock.
  // Reject shapes whose span-group count cannot be represented even though
  // each individual input dim is valid: the 64-bit cost model below is the
  // primary guard, this is the explicit representability contract.
  if (!GroupsSpanFits(groups, si.d)) {
    return GRAPH_FAILED;
  }
  const uint32_t rowBlock = PickRowBlock(si.d, groups);
  if (rowBlock == 0) {
    return GRAPH_FAILED;
  }

  // Row blocks striped over cores: block range [blockIdx*B/coreNum, ...).
  const uint32_t blocks = CeilDiv(si.m, rowBlock);
  uint32_t blockDim = (blocks < aivNum) ? blocks : aivNum;
  if (blockDim == 0) {
    blockDim = kMinBlockDim;
  }
  return WriteTiling(context, si, rowBlock, blockDim, epsilon) ? GRAPH_SUCCESS : GRAPH_FAILED;
}
}  // namespace

static IMPL_OP_OPTILING(FusedQKNormRopeBSH)
  .Tiling(FusedQKNormRopeBSHTilingFunc, sizeof(fused_tiling_detail::FusedQKNormRopeBSHTilingData));
