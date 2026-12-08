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
#include "fused_modulated_residual_layer_norm_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input indices of FusedModulatedResidualLayerNorm.
constexpr uint32_t kX1Input = 0;
constexpr uint32_t kX2Input = 1;
constexpr uint32_t kGateInput = 2;
constexpr uint32_t kScaleInput = 3;
// Attr indices (declaration order in the OpDef).
constexpr uint32_t kEpsilonAttr = 0;
constexpr uint32_t kSplitRowAttr = 1;
constexpr uint32_t kX2ScaleAttr = 2;
// dav_m200 has no DataCopyPad: the row length, every NZ 16-element segment and
// every row base must stay 32B aligned, hence N % 16 == 0 (N=2048/4096 both
// qualify). 16 elements * 2B = one 32B block.
constexpr uint32_t kAlignCols = 16;
constexpr uint32_t kMinCols = 16;
constexpr uint32_t kModulationRows = 2;  // gate/scale are [2, N]
constexpr uint32_t kModulationRank = 2;  // [2, N] input rank
// Upper bound on the flattened element count. The tiling and kernel carry the
// row count and row length as uint32, so reject a product that cannot be
// addressed without wrapping before any of it reaches the device.
constexpr uint64_t kMaxTotalElements = 0x7FFFFFFFULL;
constexpr uint32_t kRowBlockCandidates[] = {8, 7, 6, 5, 4, 3, 2, 1};
// Plain count-form vector ops (Cast/Mul/Add with int32 count) run over the
// whole [R, N] block in one instruction each: counter-mode masks have no
// repeat cap, but the largest flat counts verified on this chip are 16384, so
// R*N is capped there.
constexpr uint32_t kMaxFlatCount = 16384;
// UB budget: the 200KB conservative cap minus the margin that keeps every
// candidate inside the ~196KB empirically proven envelope. Must match the
// kernel's ClampRowBlock formula (op_kernel/..._tiling_data.h / .h).
constexpr uint32_t kUbBudgetBytes = 200 * 1024;
constexpr uint32_t kUbMarginBytes = 4 * 1024;
constexpr uint32_t kUbSlackBytes = 512;
// DataCopyParams blockCount and strides are uint16 (strides in 32B blocks).
constexpr uint32_t kMaxCopyParam = 65535;
constexpr uint32_t kMinBlockDim = 1;
constexpr float kDefaultEpsilon = 1e-5f;
constexpr float kDefaultX2Scale = 1.0f;
// Kernel InitBuffer footprint coefficients (bytes per unit of the named dim):
//   kSets * 2 * R*N fp16  input double buffer
//   2 * R*N fp32          work tile + ladder scratch
//   2 * N fp32            eg table
//   2 * N fp16            es table
//   3 * [R, 8] fp32       rstd slots
constexpr uint32_t kF16PerElem = 2;
constexpr uint32_t kF32PerElem = 4;
constexpr uint32_t kSetCount = 2;
constexpr uint32_t kSlotStrideF32 = 8;
constexpr uint32_t kSlotSlices = 3;
// NZ storage trailing dims for a logical [P..., M, N] fp16 tensor:
// [P..., n1, m1t, 16, 16] (16x16 fractal row-major, C0 bytes per block).
constexpr uint32_t kNzInnerDim = 16;
constexpr uint32_t kNzTailDims = 4;   // trailing dims that describe the NZ layout
constexpr uint32_t kNzM1tOffset = 3;  // m1t (row-fractal count) sits at dimNum-3
constexpr uint32_t kNzTailOffset = 2;

uint32_t CeilDiv(uint32_t val, uint32_t d) { return static_cast<uint32_t>((static_cast<uint64_t>(val) + d - 1U) / d); }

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

uint32_t AlignUp32(uint32_t v) { return (v + 31U) & ~31U; }

// Exact mirror of the kernel's InitBuffer footprint for one rowBlock candidate
// (see op_kernel/fused_modulated_residual_layer_norm.h FootprintBytes).
uint32_t FootprintBytes(uint32_t n, uint32_t rowBlock) {
  uint32_t bytes = AlignUp32(kSetCount * 2U * rowBlock * n * kF16PerElem);    // input double buffer
  bytes += AlignUp32(2U * rowBlock * n * kF32PerElem);                        // work + ladder scratch
  bytes += AlignUp32(2U * n * kF32PerElem);                                   // eg table
  bytes += AlignUp32(2U * n * kF16PerElem);                                   // es table
  bytes += AlignUp32(rowBlock * kSlotStrideF32 * kSlotSlices * kF32PerElem);  // sum/invStd/Newton slots
  return bytes + kUbSlackBytes;
}

// Role of the modulation tables: gate is NOT tanh'ed, scale is NOT 1+. Only the
// row count is validated here; the kernel builds tanh(gate)*x2Scale in fp32
// and fp16(1+scale) once per core.
bool CheckModulationShape(const gert::StorageShape *shape, uint32_t n) {
  if (shape == nullptr) {
    return false;
  }
  auto storage = shape->GetStorageShape();
  return storage.GetDimNum() == kModulationRank && static_cast<uint64_t>(storage.GetDim(0)) == kModulationRows &&
         static_cast<uint64_t>(storage.GetDim(1)) == n;
}

// Flatten the logical [P..., M, N] x1 shape and detect the storage layout.
// FRACTAL_NZ storage of a logical fp16 tensor is [P..., n1, m1t, 16, 16]:
// column fractals outermost (n1 = N/16), then row blocks (m1t = M_pad/16),
// then the 16x16 fractal row-major. N is the gate/scale row length, so the
// storage trailing dims disambiguate NZ from ND: ND ends in dim == N, NZ ends
// in [.., n1, m1t, 16, 16] with n1*16 == N.
// Two forms reach this function: (1) the GE graph build passes the 16x16 NZ
// storage shape directly; (2) aclnn single-op (GetWorkspaceSize -> tiling)
// passes the LOGICAL [M, N] storage shape with format FRACTAL_NZ in the input
// Desc. Relying on the dims alone silently selected the ND path on NZ buffers.
// NZ storage form: on a trailing-dims match fill the flattened row count and
// the fractal row count (and set isNz); a shape that is not NZ falls through
// with isNz == false. The bool result is false only for an invalid NZ shape.
bool ResolveNzLayout(const gert::StorageShape *xShape, uint32_t n, uint32_t *mOut, uint32_t *m1tOut, bool &isNz) {
  auto storage = xShape->GetStorageShape();
  isNz = false;
  size_t dimNum = storage.GetDimNum();
  if (dimNum < kNzTailDims || storage.GetDim(dimNum - 1) != kNzInnerDim ||
      storage.GetDim(dimNum - kNzTailOffset) != kNzInnerDim ||
      static_cast<uint64_t>(storage.GetDim(dimNum - kNzTailDims)) * kNzInnerDim != n) {
    return true;
  }
  isNz = true;
  uint32_t m1t = static_cast<uint32_t>(storage.GetDim(dimNum - kNzM1tOffset));
  uint64_t rowsPerPrefix = static_cast<uint64_t>(m1t) * kNzInnerDim;
  uint64_t prefix = 1;
  for (size_t d = 0; d + kNzTailDims < dimNum; ++d) {
    prefix *= static_cast<uint64_t>(storage.GetDim(d));
  }
  uint64_t rows = prefix * rowsPerPrefix;
  if (rows == 0 || rows > 0xFFFFFFFFULL || m1t == 0) {
    return false;
  }
  // uint16 stride guard: NZ row segments sit m1t*512B apart, i.e. the
  // DataCopyParams stride m1t*16-1 (32B blocks).
  if (m1t * kNzInnerDim - 1 > kMaxCopyParam) {
    return false;
  }
  *mOut = static_cast<uint32_t>(rows);
  *m1tOut = m1t;
  return true;
}

// ND form (and the logical-shape NZ form: an FRACTAL_NZ Desc whose storage
// shape is the logical [M, N] is padded to whole 16-row fractals).
bool ResolveNdLayout(const gert::StorageShape *xShape, ge::Format fmt, uint32_t n, uint32_t *mOut, uint32_t *isNzOut,
                     uint32_t *m1tOut) {
  auto storage = xShape->GetStorageShape();
  size_t dimNum = storage.GetDimNum();
  if (static_cast<uint64_t>(storage.GetDim(dimNum - 1)) != n) {
    return false;
  }
  uint64_t rows = 1;
  for (size_t d = 0; d + 1 < dimNum; ++d) {
    rows *= static_cast<uint64_t>(storage.GetDim(d));
  }
  if (rows == 0 || rows > 0xFFFFFFFFULL) {
    return false;
  }
  if (fmt == ge::FORMAT_FRACTAL_NZ) {
    // NZ format with a logical storage shape: only the flat 2-D form is
    // supported (a leading prefix dim would need per-prefix row padding that
    // the kernel's row flattening does not model).
    if (dimNum != kModulationRank) {
      return false;
    }
    uint64_t m1t = (rows + kNzInnerDim - 1) / kNzInnerDim;
    if (m1t == 0 || m1t * kNzInnerDim - 1 > kMaxCopyParam) {
      return false;
    }
    *mOut = static_cast<uint32_t>(m1t * kNzInnerDim);
    *isNzOut = 1;
    *m1tOut = static_cast<uint32_t>(m1t);
    return true;
  }
  *mOut = static_cast<uint32_t>(rows);
  *isNzOut = 0;
  *m1tOut = 0;
  return true;
}

bool StorageDiffersFromOrigin(const gert::StorageShape *shape) {
  // A fractal NZ storage view has a different origin (logical) shape from its
  // storage shape; for a true ND tensor the two are identical. Combining this
  // with the declared format keeps a 4-D ND tensor whose trailing dims happen
  // to look like 16x16 fractals out of the NZ branch.
  const auto &origin = shape->GetOriginShape();
  const auto &storage = shape->GetStorageShape();
  if (origin.GetDimNum() != storage.GetDimNum()) {
    return true;
  }
  for (size_t d = 0; d < origin.GetDimNum(); ++d) {
    if (origin.GetDim(d) != storage.GetDim(d)) {
      return true;
    }
  }
  return false;
}

bool ResolveLayout(const gert::StorageShape *xShape, ge::Format fmt, uint32_t n, uint32_t *mOut, uint32_t *isNzOut,
                   uint32_t *m1tOut) {
  if (xShape->GetStorageShape().GetDimNum() == 0) {
    return false;
  }
  const bool mayBeNzStorage = fmt == ge::FORMAT_FRACTAL_NZ || StorageDiffersFromOrigin(xShape);
  if (mayBeNzStorage) {
    bool isNz = false;
    if (!ResolveNzLayout(xShape, n, mOut, m1tOut, isNz)) {
      return false;
    }
    if (isNz) {
      *isNzOut = 1;
      return true;
    }
  }
  return ResolveNdLayout(xShape, fmt, n, mOut, isNzOut, m1tOut);
}

// x2 must have the exact same storage layout as x1: the kernel reads both with
// the same row addressing.
bool SameStorageShape(const gert::StorageShape *a, const gert::StorageShape *b) {
  if (a == nullptr || b == nullptr) {
    return false;
  }
  auto as = a->GetStorageShape();
  auto bs = b->GetStorageShape();
  if (as.GetDimNum() != bs.GetDimNum()) {
    return false;
  }
  for (size_t d = 0; d < as.GetDimNum(); ++d) {
    if (as.GetDim(d) != bs.GetDim(d)) {
      return false;
    }
  }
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

// Logical row layout resolved from the four input shapes: N (the gate/scale row
// length), the flattened row count M, and the detected storage layout.
struct LayoutParams {
  uint32_t n = 0;
  uint32_t m = 0;
  uint32_t isNz = 0;
  uint32_t m1t = 0;
};

// Validate the input shapes and resolve the logical layout. gate is [2, N]: its
// second dim IS the row length N.
bool ResolveLayoutParams(const TilingContext *context, LayoutParams &params) {
  auto x1Shape = context->GetInputShape(kX1Input);
  auto x2Shape = context->GetInputShape(kX2Input);
  auto gateShape = context->GetInputShape(kGateInput);
  auto scaleShape = context->GetInputShape(kScaleInput);
  if (x1Shape == nullptr || x2Shape == nullptr || gateShape == nullptr || scaleShape == nullptr) {
    return false;
  }
  auto gateStorage = gateShape->GetStorageShape();
  if (gateStorage.GetDimNum() != kModulationRank || gateStorage.GetDim(0) != kModulationRows) {
    return false;
  }
  uint64_t nU = static_cast<uint64_t>(gateStorage.GetDim(1));
  if (nU < kMinCols || nU % kAlignCols != 0 || nU > 0xFFFFFFFFULL) {
    return false;
  }
  params.n = static_cast<uint32_t>(nU);
  if (!CheckModulationShape(scaleShape, params.n)) {
    return false;
  }
  // The storage layout is declared by the input Desc (aclnn reports the
  // logical storage shape for NZ, so the shape alone is not enough).
  ge::Format x1Fmt = ge::FORMAT_ND;
  auto x1Desc = context->GetInputDesc(kX1Input);
  if (x1Desc != nullptr) {
    x1Fmt = x1Desc->GetFormat().GetStorageFormat();
  }
  if (!ResolveLayout(x1Shape, x1Fmt, params.n, &params.m, &params.isNz, &params.m1t)) {
    return false;
  }
  if (!SameStorageShape(x1Shape, x2Shape)) {
    return false;
  }
  // uint16 blockCount guard: the per-row NZ gather/scatter is n/16 blocks.
  return params.n / kNzInnerDim <= kMaxCopyParam;
}

// Rows past the logical M (NZ pad rows) always take the image row anyway.
int64_t ClampSplitRow(int64_t splitRow, uint32_t rows) {
  if (splitRow < 0) {
    return 0;
  }
  if (splitRow > static_cast<int64_t>(rows)) {
    return static_cast<int64_t>(rows);
  }
  return splitRow;
}

// Largest row block that fits the proven UB envelope with the double-buffered
// input sets and keeps the flat vector passes inside the verified counter-mode
// envelope. N=4096 -> R=2 (176KB), N=2048 -> R=5 (185KB).
bool FindRowBlock(uint32_t n, uint32_t &rowBlock) {
  for (uint32_t r = 0; r < sizeof(kRowBlockCandidates) / sizeof(kRowBlockCandidates[0]); ++r) {
    uint32_t cand = kRowBlockCandidates[r];
    if (FootprintBytes(n, cand) <= kUbBudgetBytes - kUbMarginBytes && cand * n <= kMaxFlatCount) {
      rowBlock = cand;
      return true;
    }
  }
  return false;
}

// Tiling fields that are not part of the resolved input layout.
struct TilingConfig {
  uint32_t rowBlock = 0;
  uint32_t blockDim = 0;
  int64_t splitRow = 0;
  float epsilon = kDefaultEpsilon;
  float x2Scale = kDefaultX2Scale;
};

// Parse the attributes and derive the launch geometry from the row block.
// Row blocks are striped over cores; never launch more cores than there are
// blocks. The kernel derives its block range as
// [blockIdx*blocks/coreNum, (blockIdx+1)*blocks/coreNum), rows
// [start*R, min(end*R, m)).
bool ResolveTilingConfig(const TilingContext *context, const LayoutParams &params, uint32_t aivNum, TilingConfig &cfg) {
  if (static_cast<uint64_t>(params.m) * params.n > kMaxTotalElements) {
    return false;
  }
  ParseAttrs(context, cfg.epsilon, cfg.splitRow, cfg.x2Scale);
  cfg.splitRow = ClampSplitRow(cfg.splitRow, params.m);
  if (!FindRowBlock(params.n, cfg.rowBlock)) {
    return false;
  }
  uint32_t blocks = CeilDiv(params.m, cfg.rowBlock);
  cfg.blockDim = (blocks < aivNum) ? blocks : aivNum;
  if (cfg.blockDim == 0) {
    cfg.blockDim = kMinBlockDim;
  }
  return true;
}

// Mirror the resolved geometry into the 48B struct shared with the kernel.
void FillTilingData(FusedModulatedResidualLayerNormTilingData *td, const LayoutParams &params,
                    const TilingConfig &cfg) {
  td->coreNum = cfg.blockDim;
  td->rows = params.m;
  td->hidden = params.n;
  td->rowBlock = cfg.rowBlock;
  td->splitRow = static_cast<uint32_t>(cfg.splitRow);
  td->isNz = params.isNz;
  td->m1t = params.m1t;
  td->epsilon = cfg.epsilon;
  td->x2Scale = cfg.x2Scale;
  td->invHidden = 1.0f / static_cast<float>(params.n);
}

uint32_t FusedModulatedResidualLayerNormTilingFunc(TilingContext *context) {
  uint32_t aivNum = 0;
  if (!GetPlatformInfo(context, aivNum)) {
    return GRAPH_FAILED;
  }
  LayoutParams params;
  if (!ResolveLayoutParams(context, params)) {
    return GRAPH_FAILED;
  }
  TilingConfig cfg;
  if (!ResolveTilingConfig(context, params, aivNum, cfg)) {
    return GRAPH_FAILED;
  }
  auto td = context->GetTilingData<FusedModulatedResidualLayerNormTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  FillTilingData(td, params, cfg);

  context->SetBlockDim(cfg.blockDim);
  context->SetTilingKey(0);

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    // No device workspace: both inputs stream straight from the sub-layer GEMM.
    ws[0] = 0;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(FusedModulatedResidualLayerNorm)
  .Tiling(FusedModulatedResidualLayerNormTilingFunc, sizeof(FusedModulatedResidualLayerNormTilingData));
