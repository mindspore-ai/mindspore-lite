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
#include "fused_modulated_residual_layer_norm_nz_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input indices of FusedModulatedResidualLayerNormNz.
constexpr uint32_t kX1Input = 0;
constexpr uint32_t kX2Input = 1;
constexpr uint32_t kGateInput = 2;
constexpr uint32_t kScaleInput = 3;
// Attr indices (declaration order in the OpDef).
constexpr uint32_t kEpsilonAttr = 0;
constexpr uint32_t kSplitRowAttr = 1;
constexpr uint32_t kX2ScaleAttr = 2;
constexpr uint32_t kGroupRows = 16;  // one y NZ row-fractal group
constexpr uint32_t kAlignCols = 16;
constexpr uint32_t kMinCols = 16;
constexpr uint32_t kModulationRows = 2;
constexpr size_t kMinRank = 2;
constexpr uint64_t kMaxHidden = 4096;
constexpr uint32_t kModulationRank = 2;
constexpr uint32_t kMaxCopyParam = 65535;
constexpr float kDefaultEpsilon = 1e-5f;
constexpr float kDefaultX2Scale = 1.0f;
// Exact InitBuffer footprint for one n plus the TBuf 32B-alignment slack.
// Mirrors the kernel side:
//   base = hold 16*n fp16 (32n) + x1 2*n fp16 (4n) + x2 2*n fp16 (4n)
//        + work n fp32 (4n) + tmp n fp32 (4n) + eg 2*n fp32 (8n)
//        + es row-0 n fp16 (2n) = 58n
//   out double buffer = 2 * 16 * chunkCols * 2 bytes,
//   chunkCols = min(n, 256); n > 256 must be a multiple of 256.
constexpr uint32_t kBaseBytesPerCol = 58;
constexpr uint32_t kChunkCols = 256;
constexpr uint32_t kSlotBytes = 128;
constexpr uint32_t kUbSlackBytes = 512;
// 255 KB cap keeps the allocation under the 256 KB dav_m200 UB with margin.
constexpr uint32_t kUbBudgetBytes = 255 * 1024;

bool GetPlatformInfo(const TilingContext *context, uint32_t &aivNum, uint64_t &ubBytes) {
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

bool CheckModulationShape(const gert::StorageShape *shape, uint32_t n) {
  if (shape == nullptr) {
    return false;
  }
  auto storage = shape->GetStorageShape();
  return storage.GetDimNum() == kModulationRank && static_cast<uint64_t>(storage.GetDim(0)) == kModulationRows &&
         static_cast<uint64_t>(storage.GetDim(1)) == n;
}

// Flatten the ND x1 shape [P..., M, N] to total rows prod(P..., M); the row
// groups of 16 and row-wise semantics do not depend on the leading dims.
// #lizard forgives
bool ResolveShape(const TilingContext *context, uint32_t &rows, uint32_t &n) {
  auto x1Shape = context->GetInputShape(kX1Input);
  auto x2Shape = context->GetInputShape(kX2Input);
  auto gateShape = context->GetInputShape(kGateInput);
  auto scaleShape = context->GetInputShape(kScaleInput);
  if (x1Shape == nullptr || x2Shape == nullptr || gateShape == nullptr || scaleShape == nullptr) {
    return false;
  }
  auto x1 = x1Shape->GetStorageShape();
  auto x2 = x2Shape->GetStorageShape();
  const size_t rank = x1.GetDimNum();
  if (rank < kMinRank || x2.GetDimNum() != rank) {
    return false;
  }
  for (size_t d = 0; d < rank; ++d) {
    if (x1.GetDim(d) != x2.GetDim(d)) {
      return false;
    }
  }
  const int64_t nDim = x1.GetDim(rank - 1);
  if (nDim <= 0) {
    return false;
  }
  uint64_t m = 1;
  for (size_t d = 0; d + 1 < rank; ++d) {
    const int64_t dim = x1.GetDim(d);
    if (dim <= 0 || m > 0x7FFFFFFFULL / static_cast<uint64_t>(dim)) {
      return false;
    }
    m *= static_cast<uint64_t>(dim);
  }
  const uint64_t hidden = static_cast<uint64_t>(nDim);
  if (m % kGroupRows != 0 || hidden % kAlignCols != 0 || hidden < kMinCols || hidden > 0xFFFFFFFFULL) {
    return false;
  }
  if (hidden > kChunkCols && hidden % kChunkCols != 0) {
    return false;
  }
  // Batched RowSum reduces 4 rows at once: 4 * hidden <= 16384 lanes.
  if (hidden > kMaxHidden) {
    return false;
  }
  if (m / kGroupRows > 0xFFFFFFFFULL || m > 0x7FFFFFFFULL) {
    return false;
  }
  if (!CheckModulationShape(gateShape, static_cast<uint32_t>(hidden)) ||
      !CheckModulationShape(scaleShape, static_cast<uint32_t>(hidden))) {
    return false;
  }
  rows = static_cast<uint32_t>(m);
  n = static_cast<uint32_t>(hidden);
  return true;
}

void ParseAttrs(const TilingContext *context, float &epsilon, int64_t &splitRow, float &x2Scale) {
  epsilon = kDefaultEpsilon;
  splitRow = 0;
  x2Scale = kDefaultX2Scale;
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return;
  }
  auto epsPtr = attrs->GetAttrPointer<float>(kEpsilonAttr);
  if (epsPtr != nullptr) {
    epsilon = *epsPtr;
  }
  auto splitPtr = attrs->GetAttrPointer<int64_t>(kSplitRowAttr);
  if (splitPtr != nullptr) {
    splitRow = *splitPtr;
  }
  auto scalePtr = attrs->GetAttrPointer<float>(kX2ScaleAttr);
  if (scalePtr != nullptr) {
    x2Scale = *scalePtr;
  }
}

uint32_t FusedModulatedResidualLayerNormNzTilingFunc(TilingContext *context) {
  uint32_t aivNum = 0;
  uint64_t ubBytes = 0;
  if (!GetPlatformInfo(context, aivNum, ubBytes)) {
    return GRAPH_FAILED;
  }
  uint32_t rows = 0;
  uint32_t n = 0;
  if (!ResolveShape(context, rows, n)) {
    return GRAPH_FAILED;
  }
  const uint32_t chunkCols = (n < kChunkCols) ? n : kChunkCols;
  const uint64_t chunkBytes = static_cast<uint64_t>(kGroupRows) * chunkCols * sizeof(uint16_t);
  const uint64_t footprint = static_cast<uint64_t>(kBaseBytesPerCol) * n + 2U * chunkBytes + kSlotBytes + kUbSlackBytes;
  const uint64_t budget = (ubBytes < kUbBudgetBytes) ? ubBytes : kUbBudgetBytes;
  if (footprint > budget) {
    return GRAPH_FAILED;
  }
  const uint32_t m1 = rows / kGroupRows;
  const uint32_t n1 = n / kAlignCols;
  const uint64_t nzDstStride = static_cast<uint64_t>(m1) * kGroupRows - kGroupRows;
  if (m1 == 0 || n1 == 0 || n1 > kMaxCopyParam || m1 > kMaxCopyParam || nzDstStride > kMaxCopyParam ||
      n1 * m1 > 0xFFFFFFFFULL) {
    return GRAPH_FAILED;
  }
  float epsilon = kDefaultEpsilon;
  int64_t splitRow = 0;
  float x2Scale = kDefaultX2Scale;
  ParseAttrs(context, epsilon, splitRow, x2Scale);
  if (splitRow < 0) {
    splitRow = 0;
  }
  if (splitRow > static_cast<int64_t>(rows)) {
    splitRow = static_cast<int64_t>(rows);
  }
  uint32_t blockDim = (m1 < aivNum) ? m1 : aivNum;
  if (blockDim == 0) {
    blockDim = 1;
  }
  auto td = context->GetTilingData<tiling_detail::FusedModulatedResidualLayerNormNzTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  td->coreNum = blockDim;
  td->rows = rows;
  td->hidden = n;
  td->splitRow = static_cast<uint32_t>(splitRow);
  td->m1 = m1;
  td->n1 = n1;
  td->reserved0 = 0;
  td->reserved1 = 0;
  td->epsilon = epsilon;
  td->x2Scale = x2Scale;
  td->invHidden = 1.0f / static_cast<float>(n);
  td->reserved2 = 0.0f;
  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);
  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_OPTILING(FusedModulatedResidualLayerNormNz)
  .Tiling(FusedModulatedResidualLayerNormNzTilingFunc,
          sizeof(tiling_detail::FusedModulatedResidualLayerNormNzTilingData));
