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
#include "fused_add_rms_norm_mixed_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input indices of FusedAddRmsNormMixed.
constexpr uint32_t kXInput = 0;
constexpr uint32_t kResidualInput = 1;
constexpr uint32_t kGammaInput = 2;
// Attr index (declaration order in fused_add_rms_norm_mixed.cpp).
constexpr size_t kEpsilonAttr = 0;
// The fp32 reduce steps 64 lanes per repeat.
constexpr uint32_t kReduceLanes = 64;
constexpr uint32_t kMinD = 64;
// The kernel keeps gamma resident in an 8 KB fp32 staging buffer; this is the
// real upper bound on the reduced dim (mirrors kGammaUbBytes in the kernel).
constexpr uint32_t kGammaUbBytes = 8 * 1024;
constexpr uint32_t kMaxD = kGammaUbBytes / sizeof(float);
// A row-reducing op needs at least a row axis and the reduced axis.
constexpr size_t kMinRank = 2;
// Per-element UB footprint: x fp16 ping-pong (2*2B) + residual fp32 ping-pong
// (2*4B) + y fp16 ping-pong (2*2B) + the fp32 add/square work tile (4B) and the
// fp32 pass-2 tile (4B) = 24B.
constexpr uint32_t kUbBytesPerRow = 24;
// Fixed scratch: 3 per-row fp32 vectors (sum, partial, inv) of kMaxRowBlock.
constexpr uint32_t kBlockScratchBytes = 3 * 8 * sizeof(float);
constexpr uint32_t kMaxRowBlock = 8;
constexpr uint32_t kUbReserveBytes = 4096;
constexpr float kDefaultEps = 1e-6f;

// Everything the kernel needs from the validated input shapes / platform.
struct TilingParams {
  uint64_t rows{0};
  uint32_t d{0};
  uint32_t rowBlock{0};
  uint32_t coreNum{1};
  float eps{kDefaultEps};
};

uint32_t CeilDiv(uint64_t val, uint64_t d) { return static_cast<uint32_t>((val + d - 1) / d); }

bool GetPlatformInfo(TilingContext *context, uint32_t &aicNum, uint64_t &ubBytes) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  aicNum = platform.GetCoreNum();
  if (aicNum == 0) {
    aicNum = platform.GetCoreNumAiv();
  }
  ubBytes = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
  return aicNum > 0 && ubBytes > 0;
}

float ParseEpsilon(TilingContext *context) {
  float eps = kDefaultEps;
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return eps;
  }
  const float *epsPtr = attrs->GetAttrPointer<float>(kEpsilonAttr);
  if (epsPtr != nullptr) {
    eps = *epsPtr;
  }
  return eps;
}

// Rows = product of every dim but the last one; overflow-safe (the kernel keeps
// the row count in uint32).
bool ComputeRows(const gert::Shape &shape, size_t dimNum, uint64_t &rows) {
  rows = 1;
  for (size_t i = 0; i + 1 < dimNum; ++i) {
    const int64_t dim = shape.GetDim(i);
    if (dim <= 0 || static_cast<uint64_t>(dim) > UINT32_MAX / rows) {
      return false;
    }
    rows *= static_cast<uint64_t>(dim);
  }
  return true;
}

// The normalised dim must be a multiple of the 64-lane reduce group and fit in
// the kernel's uint32 arithmetic.
bool ReadReducedDim(const gert::Shape &shape, size_t dimNum, int64_t &dDim, uint32_t &d) {
  dDim = shape.GetDim(dimNum - 1);
  if (dDim < static_cast<int64_t>(kMinD) || dDim % kReduceLanes != 0 || dDim > static_cast<int64_t>(kMaxD)) {
    return false;
  }
  d = static_cast<uint32_t>(dDim);
  return true;
}

// residual must have exactly the same storage shape as x.
bool IsSameShape(const gert::Shape &lhs, const gert::Shape &rhs, size_t dimNum) {
  if (rhs.GetDimNum() != dimNum) {
    return false;
  }
  for (size_t i = 0; i < dimNum; ++i) {
    if (rhs.GetDim(i) != lhs.GetDim(i)) {
      return false;
    }
  }
  return true;
}

// gamma must be 1-D with length d.
bool IsGammaShape(const gert::Shape &gamma, int64_t dDim) { return gamma.GetDimNum() == 1 && gamma.GetDim(0) == dDim; }

// rowBlock from the per-element UB footprint; the kernel caps it at kMaxRowBlock.
uint32_t ComputeRowBlock(uint64_t ubBytes, uint32_t d) {
  const uint64_t usable =
    (ubBytes > kUbReserveBytes + kBlockScratchBytes) ? ubBytes - kUbReserveBytes - kBlockScratchBytes : 0;
  const uint64_t fitRows = usable / (static_cast<uint64_t>(kUbBytesPerRow) * d);
  return (fitRows > kMaxRowBlock) ? kMaxRowBlock : static_cast<uint32_t>(fitRows);
}

void FillTilingData(TilingContext *context, tiling_detail::FusedAddRmsNormMixedTilingData *td,
                    const TilingParams &params) {
  const uint32_t totalBlocks = CeilDiv(params.rows, params.rowBlock);
  uint32_t blockDim = (totalBlocks < params.coreNum) ? totalBlocks : params.coreNum;
  if (blockDim == 0) {
    blockDim = 1;
  }
  td->coreNum = blockDim;
  td->m = static_cast<uint32_t>(params.rows);
  td->d = params.d;
  td->rowBlock = params.rowBlock;
  td->eps = params.eps;
  td->invD = 1.0f / static_cast<float>(params.d);
  td->reserved0 = 0;
  td->reserved1 = 0;

  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    ws[0] = 0;
  }
}

uint32_t FusedAddRmsNormMixedTilingFunc(TilingContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  auto resShape = context->GetInputShape(kResidualInput);
  auto gammaShape = context->GetInputShape(kGammaInput);
  if (xShape == nullptr || resShape == nullptr || gammaShape == nullptr) {
    return GRAPH_FAILED;
  }

  const auto &storage = xShape->GetStorageShape();
  const size_t dimNum = storage.GetDimNum();
  if (dimNum < kMinRank) {
    return GRAPH_FAILED;
  }
  TilingParams params;
  int64_t dDim = 0;
  if (!ComputeRows(storage, dimNum, params.rows) || !ReadReducedDim(storage, dimNum, dDim, params.d)) {
    return GRAPH_FAILED;
  }

  // residual must mirror x; gamma must be [d].
  if (!IsSameShape(storage, resShape->GetStorageShape(), dimNum) ||
      !IsGammaShape(gammaShape->GetStorageShape(), dDim)) {
    return GRAPH_FAILED;
  }

  uint64_t ubBytes = 0;
  if (!GetPlatformInfo(context, params.coreNum, ubBytes)) {
    return GRAPH_FAILED;
  }
  params.rowBlock = ComputeRowBlock(ubBytes, params.d);
  if (params.rowBlock == 0) {
    return GRAPH_FAILED;
  }
  params.eps = ParseEpsilon(context);

  auto td = context->GetTilingData<tiling_detail::FusedAddRmsNormMixedTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  FillTilingData(context, td, params);
  return GRAPH_SUCCESS;
}
}  // namespace

namespace {
// The registration object is only needed for its static initializer, so it
// stays file-local.
IMPL_OP_OPTILING(FusedAddRmsNormMixed)
  .Tiling(FusedAddRmsNormMixedTilingFunc, sizeof(tiling_detail::FusedAddRmsNormMixedTilingData));
}  // namespace
