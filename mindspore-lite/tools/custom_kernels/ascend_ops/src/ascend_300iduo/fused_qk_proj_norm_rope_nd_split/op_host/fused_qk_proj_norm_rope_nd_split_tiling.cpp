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
#include <cstdlib>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "fused_qk_proj_norm_rope_nd_split_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
constexpr uint32_t kXInput = 0;
constexpr uint32_t kWqInput = 1;
constexpr uint32_t kWkInput = 2;
constexpr uint32_t kGqInput = 3;
constexpr uint32_t kGkInput = 4;
constexpr uint32_t kCosInput = 5;
constexpr uint32_t kSinInput = 6;
constexpr uint32_t kQImgOutput = 0;
constexpr uint32_t kQTxtOutput = 1;
constexpr uint32_t kKOutput = 2;
constexpr uint32_t kKTxtOutput = 3;
constexpr size_t kAttrNumHeads = 0;
constexpr size_t kAttrHeadDim = 1;
constexpr size_t kAttrEpsilon = 2;
constexpr size_t kAttrTextLen = 3;

constexpr uint32_t kXRank = 3;
constexpr uint32_t kWRank = 2;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRopeHalf = kHeadDim / 2;
constexpr uint32_t kTileM = 256;
constexpr uint32_t kAligned = 16;
constexpr uint32_t kKAlign = 256;
constexpr uint32_t kTextLenAlign = 32;
constexpr uint32_t kMaxWaveCount = 8;
constexpr float kDefaultEpsilon = 1e-6f;

template <typename T>
const T *AttrPtr(const RuntimeAttrs *attrs, size_t index) {
  if (attrs == nullptr || index >= attrs->GetAttrNum()) {
    return nullptr;
  }
  return attrs->GetAttrPointer<T>(index);
}

int64_t Numel(const gert::Shape &shape) {
  int64_t n = 1;
  for (size_t i = 0; i < shape.GetDimNum(); ++i) {
    const int64_t d = shape.GetDim(i);
    if (d < 0) {
      return -1;
    }
    n *= d;
  }
  return n;
}

bool GetAicNum(const TilingContext *context, uint32_t &out) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  out = platform.GetCoreNumAic();
  if (out == 0) {
    out = platform.GetCoreNum();
  }
  return out > 0;
}

// cppcheck-suppress constParameterPointer
bool CheckDtypes(TilingContext *context) {
  for (uint32_t idx = kXInput; idx <= kSinInput; ++idx) {
    auto desc = context->GetInputDesc(idx);
    if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
      return false;
    }
  }
  for (uint32_t idx = kQImgOutput; idx <= kKTxtOutput; ++idx) {
    auto desc = context->GetOutputDesc(idx);
    if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
      return false;
    }
  }
  return true;
}

// #lizard forgives
uint32_t FusedQkProjNormRopeNdSplitTilingFunc(TilingContext *context) {
  if (!CheckDtypes(context)) {
    return GRAPH_FAILED;
  }
  const gert::StorageShape *xS = context->GetInputShape(kXInput);
  const gert::StorageShape *wqShape = context->GetInputShape(kWqInput);
  const gert::StorageShape *wkS = context->GetInputShape(kWkInput);
  const gert::StorageShape *gqS = context->GetInputShape(kGqInput);
  const gert::StorageShape *gkS = context->GetInputShape(kGkInput);
  const gert::StorageShape *cosS = context->GetInputShape(kCosInput);
  const gert::StorageShape *sinS = context->GetInputShape(kSinInput);
  if (xS == nullptr || wqShape == nullptr || wkS == nullptr || gqS == nullptr || gkS == nullptr || cosS == nullptr ||
      sinS == nullptr) {
    return GRAPH_FAILED;
  }
  const gert::Shape &x = xS->GetOriginShape();
  const gert::Shape &wq = wqShape->GetOriginShape();
  const gert::Shape &wk = wkS->GetOriginShape();
  const gert::Shape &gq = gqS->GetOriginShape();
  const gert::Shape &gk = gkS->GetOriginShape();
  const gert::Shape &cos = cosS->GetOriginShape();
  const gert::Shape &sin = sinS->GetOriginShape();
  if (x.GetDimNum() != kXRank || wq.GetDimNum() != kWRank || wk.GetDimNum() != kWRank) {
    return GRAPH_FAILED;
  }
  const int64_t b = x.GetDim(0);
  const int64_t s = x.GetDim(1);
  const int64_t k = x.GetDim(2);
  const int64_t n = wq.GetDim(1);
  if (b != 1 || s <= 0 || k <= 0 || n <= 0) {
    return GRAPH_FAILED;
  }
  if (wq.GetDim(0) != k || wk.GetDim(0) != k || wk.GetDim(1) != n) {
    return GRAPH_FAILED;
  }
  if ((s % kAligned) != 0 || (k % kKAlign) != 0 || (n % kHeadDim) != 0) {
    return GRAPH_FAILED;
  }
  if (gq.GetDimNum() != 1 || gq.GetDim(0) != kHeadDim || gk.GetDimNum() != 1 || gk.GetDim(0) != kHeadDim) {
    return GRAPH_FAILED;
  }
  const int64_t ropeNumel = s * static_cast<int64_t>(kRopeHalf);
  if (Numel(cos) != ropeNumel || Numel(sin) != ropeNumel) {
    return GRAPH_FAILED;
  }
  const int64_t nh = n / kHeadDim;
  const RuntimeAttrs *attrs = context->GetAttrs();
  const int64_t *nhAttr = AttrPtr<int64_t>(attrs, kAttrNumHeads);
  const int64_t *dAttr = AttrPtr<int64_t>(attrs, kAttrHeadDim);
  const float *epsPtr = AttrPtr<float>(attrs, kAttrEpsilon);
  const int64_t *textLenAttr = AttrPtr<int64_t>(attrs, kAttrTextLen);
  if (nhAttr != nullptr && *nhAttr > 0 && *nhAttr != nh) {
    return GRAPH_FAILED;
  }
  if (dAttr != nullptr && *dAttr > 0 && *dAttr != static_cast<int64_t>(kHeadDim)) {
    return GRAPH_FAILED;
  }
  if (textLenAttr == nullptr || *textLenAttr <= 0 || *textLenAttr >= s || ((*textLenAttr) % kTextLenAlign) != 0) {
    return GRAPH_FAILED;
  }
  const int64_t textLen = *textLenAttr;
  const float epsilon = (epsPtr != nullptr) ? *epsPtr : kDefaultEpsilon;
  uint32_t aicNum = 0;
  if (!GetAicNum(context, aicNum)) {
    return GRAPH_FAILED;
  }
  uint32_t coreNum = (static_cast<int64_t>(aicNum) < nh) ? aicNum : static_cast<uint32_t>(nh);
  if (coreNum == 0) {
    coreNum = 1;
  }
  if (static_cast<uint64_t>(s) > UINT32_MAX || static_cast<uint64_t>(k) > UINT32_MAX ||
      static_cast<uint64_t>(n) > UINT32_MAX) {
    return GRAPH_FAILED;
  }
  auto td = context->GetTilingData<tiling_detail::FusedQkProjNormRopeNdSplitTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  td->coreNum = coreNum;
  td->m = static_cast<uint32_t>(s);
  td->k = static_cast<uint32_t>(k);
  td->n = static_cast<uint32_t>(n);
  td->nh = static_cast<uint32_t>(nh);
  td->mTiles = (td->m + kTileM - 1U) / kTileM;
  td->text_len = static_cast<uint32_t>(textLen);
  td->epsilon = epsilon;
  td->invD = 1.0f / static_cast<float>(kHeadDim);
  const uint32_t nhU = static_cast<uint32_t>(nh);
  auto validWave = [td, nhU, coreNum](uint32_t w) -> bool {
    if (w == 1U) {
      return true;
    }
    if (w < 2U || w > kMaxWaveCount || (nhU % w) != 0U || (coreNum % (nhU / w)) != 0U) {
      return false;
    }
    const uint32_t headsPerWave = nhU / w;
    // cppcheck-suppress zerodivcond
    const uint32_t coresPerHead = coreNum / headsPerWave;
    const uint32_t mTiles = td->mTiles;
    return headsPerWave >= 1U && coresPerHead >= 1U && (headsPerWave * w) == nhU &&
           (headsPerWave * coresPerHead) == coreNum && coresPerHead <= mTiles;
  };
  // Head-wave schedule (W=2: 4 heads/wave, 2 cores/head) improves L2 reuse of x
  // and weights and is the default; R8_QKWAVE overrides it for benchmarking.
  uint32_t waveCount = validWave(2U) ? 2U : 1U;
  if (const char *envWave = std::getenv("R8_QKWAVE")) {
    const int64_t parsed = std::strtol(envWave, nullptr, 10);
    if (parsed >= 1 && parsed <= kMaxWaveCount) {
      const uint32_t w = static_cast<uint32_t>(parsed);
      if (validWave(w)) {
        waveCount = w;
      }
    }
  }
  td->reserved = waveCount;
  context->SetBlockDim(coreNum);
  context->SetTilingKey(0);
  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

namespace {
IMPL_OP_OPTILING(FusedQkProjNormRopeNdSplit)
  .Tiling(FusedQkProjNormRopeNdSplitTilingFunc, sizeof(tiling_detail::FusedQkProjNormRopeNdSplitTilingData));
}  // namespace
