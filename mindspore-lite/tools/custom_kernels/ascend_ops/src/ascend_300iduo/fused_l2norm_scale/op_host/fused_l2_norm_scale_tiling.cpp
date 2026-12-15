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
#include "fused_l2_norm_scale_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input index of FusedL2NormScale.
constexpr uint32_t kXInput = 0;
// The reduce axis is the last dim, so at least a [rows, d] rank is required.
constexpr uint32_t kMinRank = 2;
// Attr indices (declaration order in fused_l2norm_scale.cpp).
constexpr size_t kEpsAttr = 0;
constexpr size_t kScaleAttr = 1;
// The vector reduce steps 64 fp32 elements per repeat
// (ONE_REPEAT_BYTE_SIZE / sizeof(float)), so d must be a multiple of 64 for a
// clean per-row fold; d >= 64 also keeps every row copy 128B aligned (dav_m200
// has no DataCopyPad).
constexpr uint32_t kReduceLanes = 64;
constexpr uint32_t kMinD = 64;
// Per-row UB footprint: two fp16 x staging buffers (2*2B) + two fp16 y
// staging buffers (2*2B) + the fp32 square/reduce scratch (4B) = 12B per
// element. The double buffering lets MTE2 prefetch the next row block while V
// normalises the current one and MTE3 drains the previous one.
constexpr uint32_t kUbBytesPerRow = 12;
// Fixed per-block scratch: two per-row fp32 reduce buffers (sum + partial).
constexpr uint32_t kBlockScratchBytes = 2 * 64 * sizeof(float);
// Rows per block cap. 64 keeps the reduce repeat count (rowBlock repeats)
// far below the 255 instruction limit, and at d=128 the tile is ~96KB of the
// 192KB dav_m200 UB.
constexpr uint32_t kMaxRowBlock = 64;
constexpr uint32_t kUbReserveBytes = 4096;
constexpr float kDefaultEps = 1e-6f;
constexpr float kDefaultScale = 1.0f;

uint32_t CeilDiv(uint64_t val, uint64_t d) { return static_cast<uint32_t>((val + d - 1) / d); }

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

// Read the optional eps/scale attrs, falling back to the OpDef defaults
// (same pattern as FusedAddRmsNormSmoothQuant's epsilon).
void ParseAttrs(TilingContext *context, float &eps, float &scale) {
  eps = kDefaultEps;
  scale = kDefaultScale;
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return;
  }
  const float *epsPtr = attrs->GetAttrPointer<float>(kEpsAttr);
  if (epsPtr != nullptr) {
    eps = *epsPtr;
  }
  const float *scalePtr = attrs->GetAttrPointer<float>(kScaleAttr);
  if (scalePtr != nullptr) {
    scale = *scalePtr;
  }
}

uint32_t FusedL2NormScaleTilingFunc(TilingContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  if (xShape == nullptr) {
    return GRAPH_FAILED;
  }
  uint32_t aivNum = 0;
  uint64_t ubBytes = 0;
  if (!GetPlatformInfo(context, aivNum, ubBytes)) {
    return GRAPH_FAILED;
  }

  const auto &storage = xShape->GetStorageShape();
  size_t dimNum = storage.GetDimNum();
  if (dimNum < kMinRank) {
    return GRAPH_FAILED;
  }
  // Rows = product of every dim but the last; the last dim is the reduce axis.
  uint64_t rows = 1;
  for (size_t i = 0; i + 1 < dimNum; ++i) {
    const int64_t dim = storage.GetDim(i);
    if (dim <= 0 || static_cast<uint64_t>(dim) > UINT32_MAX / rows) {
      return GRAPH_FAILED;
    }
    rows *= static_cast<uint64_t>(dim);
  }
  const int64_t dDim = storage.GetDim(dimNum - 1);
  if (dDim < static_cast<int64_t>(kMinD) || dDim % kReduceLanes != 0 || static_cast<uint64_t>(dDim) > UINT32_MAX) {
    return GRAPH_FAILED;
  }
  const uint32_t d = static_cast<uint32_t>(dDim);

  // Rows per block: the largest tile that fits the platform-reported UB.
  const uint64_t usable =
    (ubBytes > kUbReserveBytes + kBlockScratchBytes) ? ubBytes - kUbReserveBytes - kBlockScratchBytes : 0;
  uint64_t fitRows = usable / (static_cast<uint64_t>(kUbBytesPerRow) * d);
  uint32_t rowBlock = (fitRows > kMaxRowBlock) ? kMaxRowBlock : static_cast<uint32_t>(fitRows);
  if (rowBlock == 0) {
    // Even a single row does not fit this platform's UB.
    return GRAPH_FAILED;
  }

  float eps = kDefaultEps;
  float scale = kDefaultScale;
  ParseAttrs(context, eps, scale);

  auto td = context->GetTilingData<tiling_detail::FusedL2NormScaleTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  const uint32_t totalBlocks = CeilDiv(rows, rowBlock);
  // dav_m200 dispatches pure-vector kernels as unified AICore tasks, so the
  // AIV core count is used as the AICore block dim (same as the other
  // vector-only ops in this directory).
  uint32_t blockDim = (totalBlocks < aivNum) ? totalBlocks : aivNum;
  if (blockDim == 0) {
    blockDim = 1;
  }
  td->coreNum = blockDim;
  td->m = static_cast<uint32_t>(rows);
  td->d = d;
  td->rowBlock = rowBlock;
  td->eps = eps;
  td->scale = scale;
  td->reserved0 = 0;
  td->reserved1 = 0;

  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    // No device workspace: x streams straight to y.
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

// Macro-generated tiling registration: the identifier in parentheses is the
// op type, not a variable; `static` keeps the generated registration object
// local to this translation unit.
static IMPL_OP_OPTILING(FusedL2NormScale)
  .Tiling(FusedL2NormScaleTilingFunc, sizeof(tiling_detail::FusedL2NormScaleTilingData));
