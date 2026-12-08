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

#include <inttypes.h>

#include <atomic>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "fused_qk_norm_rope_interleaved_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
constexpr uint32_t kXInput = 0;
constexpr uint32_t kGammaInput = 1;
constexpr uint32_t kCosInput = 2;
constexpr uint32_t kSinInput = 3;
constexpr uint32_t kYOutput = 0;
constexpr size_t kAttrNumHeads = 0;
constexpr size_t kAttrHeadDim = 1;
constexpr size_t kAttrEpsilon = 2;
constexpr size_t kAttrInterleaved = 3;

// This version is specialised for the Qwen-Image-2.1 DiT head shape. The
// kernel's vnchwconv transposes and reduce ladder are authored for D = 128 /
// A = 64; generalising is a tiling + kernel change, refused here (loud).
constexpr uint32_t kXRank = 3;  // x is [B, S, H]
constexpr uint32_t kXDimH = 2;  // H is the last x dimension
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRopeHalf = kHeadDim / 2;  // A = 64
// Rows per tile = the vnchwconv lane count (16). Tiles are [b, s-chunk of 16].
constexpr uint32_t kRowBlock = 16;
constexpr float kDefaultEpsilon = 1e-6;
constexpr uint32_t kMinBlockDim = 1;

uint32_t CeilDiv(uint32_t v, uint32_t d) { return (v + d - 1) / d; }

// Tolerant attribute lookup. GE hands a custom node an all-or-nothing
// gert::RuntimeAttrs list: a single OpDef-declared attribute absent from the
// node makes the whole list length 0. The Qwen-Image export omits num_heads
// (its torch symbolic only writes head_dim/epsilon/interleaved), so the tiling
// must be able to run with NO attributes at all: Nh/head_dim are then derived
// from the input shapes (the infershape does the same).
template <typename T>
const T *AttrPtr(const RuntimeAttrs *attrs, size_t index) {
  if (attrs == nullptr || index >= attrs->GetAttrNum()) {
    return nullptr;
  }
  return attrs->GetAttrPointer<T>(index);
}

int64_t Numel(const gert::Shape *shape) {
  if (shape == nullptr) {
    return -1;
  }
  int64_t n = 1;
  for (size_t i = 0; i < shape->GetDimNum(); ++i) {
    const int64_t d = shape->GetDim(i);
    if (d < 0) {
      return -1;
    }
    n *= d;
  }
  return n;
}

bool GetAivNum(const TilingContext *context, uint32_t &out) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  out = platform.GetCoreNumAiv();
  if (out == 0) {
    out = platform.GetCoreNum();
  }
  return out > 0;
}

// Input shape handles of FusedQKNormRopeInterleaved (see the .cpp OpDef):
// x [B, S, H], gamma [D], cos/sin [S, A] with A = D/2.
struct OpInputs {
  const gert::StorageShape *x = nullptr;
  const gert::StorageShape *gamma = nullptr;
  const gert::StorageShape *cos = nullptr;
  const gert::StorageShape *sin = nullptr;
};

// The attributes as seen by this node. All are OPTIONAL (see the .cpp OpDef):
// an absent one leaves its pointer null and its value is derived from shapes.
struct AttrValues {
  const int64_t *numHeads = nullptr;
  const int64_t *headDim = nullptr;
  float epsilon = kDefaultEpsilon;
};

// Shape/attribute values derived from the inputs and validated against each
// other, ready to be narrowed into the tiling block.
struct TilingParams {
  int64_t b = 0;
  int64_t s = 0;
  int64_t h = 0;
  int64_t nh = -1;
  int64_t d = -1;
  float epsilon = kDefaultEpsilon;
  bool isFp16 = false;
};

bool CollectInputs(const TilingContext *context, OpInputs &in) {
  in.x = context->GetInputShape(kXInput);
  in.gamma = context->GetInputShape(kGammaInput);
  in.cos = context->GetInputShape(kCosInput);
  in.sin = context->GetInputShape(kSinInput);
  return in.x != nullptr && in.gamma != nullptr && in.cos != nullptr && in.sin != nullptr;
}

// epsilon plus the advisory attributes; false when a present one contradicts the
// operator contract (only the interleaved (GPT-J) pairing is implemented).
bool CollectAttrs(const TilingContext *context, AttrValues &at) {
  const RuntimeAttrs *attrs = context->GetAttrs();
  at.numHeads = AttrPtr<int64_t>(attrs, kAttrNumHeads);
  at.headDim = AttrPtr<int64_t>(attrs, kAttrHeadDim);
  const float *epsPtr = AttrPtr<float>(attrs, kAttrEpsilon);
  if (epsPtr != nullptr) {
    at.epsilon = *epsPtr;
  }
  const int64_t *interPtr = AttrPtr<int64_t>(attrs, kAttrInterleaved);
  return interPtr == nullptr || *interPtr == 1;
}

// head_dim from gamma [D] (a positive attribute value must agree with it, 0
// means "derive from the shapes"); a negative attribute value is refused.
bool ResolveHeadDim(const gert::Shape &gStorage, const int64_t *dAttr, int64_t &d) {
  d = (gStorage.GetDimNum() == 1) ? gStorage.GetDim(0) : -1;
  if (dAttr == nullptr) {
    return true;
  }
  if (*dAttr < 0 || (d > 0 && *dAttr > 0 && d != *dAttr)) {
    return false;
  }
  if (*dAttr > 0) {
    d = *dAttr;
  }
  return true;
}

// num_heads from H = Nh*D (a positive attribute value must agree with it).
bool ResolveNumHeads(int64_t h, int64_t d, const int64_t *nhAttr, int64_t &nh) {
  nh = -1;
  if (h > 0) {
    if (d <= 0 || h % d != 0) {
      return false;
    }
    nh = h / d;
  }
  if (nhAttr == nullptr) {
    return true;
  }
  if (*nhAttr < 0 || (nh > 0 && *nhAttr > 0 && nh != *nhAttr)) {
    return false;
  }
  if (*nhAttr > 0) {
    nh = *nhAttr;
  }
  return true;
}

// A node with no attributes at all is expected (see AttrPtr), not an error: a
// DiT graph carries one q and one k node per block (128 here), so report the
// fallback once per process instead of once per node.
void WarnIfNoAttrs(TilingContext *context, const TilingParams &p) {
  const RuntimeAttrs *attrs = context->GetAttrs();
  if (attrs != nullptr && attrs->GetAttrNum() != 0) {
    return;
  }
  static std::atomic<bool> attrWarned{false};
  bool expected = false;
  if (!attrWarned.compare_exchange_strong(expected, true)) {
    return;
  }
  OP_LOGW(context->GetNodeName(),
          "node has no attributes (GE drops the whole vector when one declared attr is missing); "
          "deriving Nh=%" PRId64 " head_dim=%" PRId64 " from tensor shapes, epsilon=%g",
          p.nh, p.d, static_cast<double>(p.epsilon));
}

// Operator contract: [B, S, H] with H = Nh*D, D = 128 and every dim positive.
bool CheckDims(const TilingParams &p) {
  if (p.b <= 0 || p.s <= 0 || p.h <= 0 || p.nh <= 0 || p.d != static_cast<int64_t>(kHeadDim)) {
    return false;
  }
  return p.h == p.nh * p.d;
}

// B/S/H are narrowed into uint32 tiling fields: refuse what does not fit
// instead of truncating silently.
bool FitsUint32(const TilingParams &p) {
  return static_cast<uint64_t>(p.h) <= UINT32_MAX && static_cast<uint64_t>(p.s) <= UINT32_MAX &&
         static_cast<uint64_t>(p.b) <= UINT32_MAX;
}

// The kernel instantiates ONE TIn from dtypeFlag and interprets gamma/cos/sin as
// TIn, while y is always written as fp16. The OpDef exposes independent dtype
// combo lists per port, so mixed combinations are legal on paper; reject them
// here instead of silently misreading the GM elements in the kernel.
bool CheckDtypes(TilingContext *context, ge::DataType xDtype) {
  if (xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT) {
    return false;
  }
  for (uint32_t idx = kGammaInput; idx <= kSinInput; ++idx) {
    auto desc = context->GetInputDesc(idx);
    if (desc == nullptr || desc->GetDataType() != xDtype) {
      return false;
    }
  }
  auto yDesc = context->GetOutputDesc(kYOutput);
  return yDesc != nullptr && yDesc->GetDataType() == ge::DT_FLOAT16;
}

// gamma [D] must equal head_dim (the qk_norm per-channel weight) and cos/sin
// must be [S, A] with A = D/2.
bool CheckTensorShapes(const OpInputs &in, const TilingParams &p) {
  const auto &gStorage = in.gamma->GetStorageShape();
  if (gStorage.GetDimNum() != 1 || gStorage.GetDim(0) != p.d) {
    return false;
  }
  const int64_t ropeNumel = p.s * static_cast<int64_t>(kRopeHalf);
  if (Numel(&in.cos->GetStorageShape()) != ropeNumel || Numel(&in.sin->GetStorageShape()) != ropeNumel) {
    return false;
  }
  return true;
}

// Fill the GM tiling block and the launch geometry: 16-row tiles striped over
// the AIV cores. All staging lives in UB, so no device workspace is requested.
void WriteTilingData(TilingContext *context, const TilingParams &p, uint32_t aivNum,
                     tiling_detail::FusedQKNormRopeInterleavedTilingData *td) {
  const uint32_t ub = static_cast<uint32_t>(p.b);
  const uint32_t us = static_cast<uint32_t>(p.s);
  const uint32_t tiles = ub * CeilDiv(us, kRowBlock);
  uint32_t blockDim = (tiles < aivNum) ? tiles : aivNum;
  if (blockDim == 0) {
    blockDim = kMinBlockDim;
  }

  td->coreNum = blockDim;
  td->b = ub;
  td->s = us;
  td->h = static_cast<uint32_t>(p.h);
  td->nh = static_cast<uint32_t>(p.nh);
  td->d = static_cast<uint32_t>(p.d);
  td->epsilon = p.epsilon;
  td->invD = 1.0f / static_cast<float>(p.d);
  td->dtypeFlag = p.isFp16 ? 1U : 0U;
  td->rowBlock = kRowBlock;

  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);
  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    ws[0] = 0;  // all staging lives in UB
  }
}

uint32_t FusedQKNormRopeInterleavedTilingFunc(TilingContext *context) {
  OpInputs in;
  if (!CollectInputs(context, in)) {
    return GRAPH_FAILED;
  }
  auto xDesc = context->GetInputDesc(kXInput);
  if (xDesc == nullptr) {
    return GRAPH_FAILED;
  }
  AttrValues at;
  if (!CollectAttrs(context, at)) {
    return GRAPH_FAILED;  // only the interleaved (GPT-J) pairing is implemented
  }
  const auto &xStorage = in.x->GetStorageShape();
  if (xStorage.GetDimNum() != kXRank) {
    return GRAPH_FAILED;  // contract: [B, S, H]
  }
  const ge::DataType xDtype = xDesc->GetDataType();
  if (!CheckDtypes(context, xDtype)) {
    return GRAPH_FAILED;  // gamma/cos/sin must match x; y must be fp16
  }
  TilingParams p;
  p.b = xStorage.GetDim(0);
  p.s = xStorage.GetDim(1);
  p.h = xStorage.GetDim(kXDimH);
  p.epsilon = at.epsilon;
  // D comes from gamma [D] and Nh from H = Nh*D, so the op keeps working in a
  // GE graph whose Custom node does not carry the attributes at all.
  if (!ResolveHeadDim(in.gamma->GetStorageShape(), at.headDim, p.d)) {
    return GRAPH_FAILED;
  }
  if (!ResolveNumHeads(p.h, p.d, at.numHeads, p.nh)) {
    return GRAPH_FAILED;
  }
  WarnIfNoAttrs(context, p);
  if (!CheckDims(p) || !FitsUint32(p) || !CheckTensorShapes(in, p)) {
    return GRAPH_FAILED;
  }

  uint32_t aivNum = 0;
  if (!GetAivNum(context, aivNum)) {
    return GRAPH_FAILED;
  }
  auto td = context->GetTilingData<tiling_detail::FusedQKNormRopeInterleavedTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  p.isFp16 = xDtype == ge::DT_FLOAT16;
  WriteTilingData(context, p, aivNum, td);
  return GRAPH_SUCCESS;
}
}  // namespace

namespace {
IMPL_OP_OPTILING(FusedQKNormRopeInterleaved)
  .Tiling(FusedQKNormRopeInterleavedTilingFunc, sizeof(tiling_detail::FusedQKNormRopeInterleavedTilingData));
}  // namespace
