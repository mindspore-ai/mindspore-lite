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
#include "inner_chunk_gated_delta_rule_tiling.h"  // NOLINT(build/include_subdir)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

// The tiling-data struct lives in namespace inner_cgdr_tiling_detail; all
// references below use the qualified name (see inner_chunk_gated_delta_rule_tiling.h).

namespace {

constexpr uint32_t FP16_NUM_PER_BLOCK = 16;
constexpr uint32_t FP32_NUM_PER_BLOCK = 8;
// Chunk size is an internal implementation detail, matching the 910B operator.
constexpr uint32_t kDefaultChunkSize = 64;
// Axis index of the head-dim within the [T, H, D] query/value layouts.
constexpr int32_t kHeadDimAxis = 2;
// chunkKFp32 & kCumdecayFp32 (and chunkVFp32 & chunkAttnOutFp32) each share the
// same layout, so their byte cost is counted twice when sizing tmpBuff.
constexpr uint32_t kPairedTileCount = 2;
// Fixed workspace size requested for the op (32 MiB).
constexpr uint64_t kWorkspaceBytes = 32ULL * 1024 * 1024;
constexpr uint32_t kMatmulM = 64;
constexpr uint32_t kMatmulK = 128;
constexpr uint32_t kMatmulN = 128;
constexpr uint32_t kSmallCubeDk = 64;
constexpr uint32_t kMidSmallCubeDk = 80;
constexpr uint32_t kMediumCubeDk = 96;
constexpr uint32_t kLargeCubeDk = 128;
// Tiling-key buckets for the padded Cube tiles (kernel dispatch order).
constexpr uint32_t kTilingKeyDk64 = 0;
constexpr uint32_t kTilingKeyDk80 = 1;
constexpr uint32_t kTilingKeyDk96 = 2;
constexpr uint32_t kTilingKeyDk128 = 3;
constexpr uint32_t kCubeStageSlotCount = 4;
// Per-core GM cache for the exact FP16 K^T tile (max Dk bucket 128 x 64 half).
constexpr uint64_t kKeyCacheBytesPerCore = 128 * 64 * sizeof(uint16_t);
constexpr uint64_t kRawMatmulStageBytesPerCore =
  kCubeStageSlotCount * static_cast<uint64_t>(2 * kMatmulM * kMatmulK + kMatmulK * kMatmulN) * sizeof(uint16_t);
// Input indices for the CGDR operator.
constexpr uint32_t kQueryInput = 0;
constexpr uint32_t kValueInput = 2;
constexpr uint32_t kInitialStateInput = 4;
constexpr uint32_t kGammaInput = 6;
// Shape dimension indices within the [T, H, D] layout.
constexpr uint32_t kDimT = 0;
constexpr uint32_t kDimH = 1;
// Minimum block dimension for AIV core dispatch.
constexpr uint32_t kMinBlockDim = 1;
// Number of workspace slots requested from the runtime.
constexpr uint32_t kWorkspaceCount = 1;

uint32_t CeilAlign(uint32_t val, uint32_t align) { return (val + align - 1) / align * align; }
uint32_t DivCeil(uint32_t val, uint32_t divisor) { return (val + divisor - 1) / divisor; }

// Collected query/value shape dimensions used across the tiling helpers.
struct ShapeDims {
  uint32_t t;      // total sequence length
  uint32_t hqk;    // number of q/k heads
  uint32_t dk;     // key head dim
  uint32_t hv;     // number of value heads
  uint32_t dv;     // value head dim
  uint32_t batch;  // batch size from initial_state
};

// Query the platform for the AIV core count and UB size. Returns false on any null handle.
bool GetPlatformInfo(TilingContext *context, uint32_t &aivNum, int64_t &ubSize) {
  if (context == nullptr) {
    return false;
  }
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  aivNum = platform.GetCoreNumAiv();
  if (aivNum == 0) {
    aivNum = platform.GetCoreNum();
  }
  uint64_t ubSize64 = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize64);
  ubSize = static_cast<int64_t>(ubSize64);
  return true;
}

// Extract the [T, Hqk, Dk] query and [*, Hv, Dv] value dims. Returns false on a null shape handle.
bool ParseShapeDims(const TilingContext *context, ShapeDims &dims) {
  auto queryShape = context->GetInputShape(kQueryInput);
  auto valueShape = context->GetInputShape(kValueInput);
  auto initialStateShape = context->GetInputShape(kInitialStateInput);
  if (queryShape == nullptr || valueShape == nullptr || initialStateShape == nullptr) {
    return false;
  }
  const auto &qDims = queryShape->GetStorageShape();
  const auto &vDims = valueShape->GetStorageShape();
  const auto &stateDims = initialStateShape->GetStorageShape();
  dims.t = qDims.GetDim(kDimT);
  dims.hqk = qDims.GetDim(kDimH);
  dims.dk = qDims.GetDim(kHeadDimAxis);
  dims.hv = vDims.GetDim(kDimH);
  dims.dv = vDims.GetDim(kHeadDimAxis);
  dims.batch = stateDims.GetDim(kDimT);
  return true;
}

// Read the optional scale_value attr (idx 0), falling back to the public default.
void ParseAttrs(const TilingContext *context, float &scaleValueAttr) {
  scaleValueAttr = 1.0f;
  auto attrs = context->GetAttrs();
  if (attrs == nullptr || attrs->GetAttrNum() == 0) {
    return;
  }
  const float *scalePtr = attrs->GetAttrPointer<float>(0);
  if (scalePtr != nullptr) {
    scaleValueAttr = *scalePtr;
  }
}

bool HasGamma(const TilingContext *context) {
  return context->GetOptionalInputDesc(kGammaInput) != nullptr &&
         context->GetOptionalInputTensor(kGammaInput) != nullptr &&
         context->GetOptionalInputShape(kGammaInput) != nullptr;
}

// Total tmpBuff bytes for a candidate vStep. V temporaries are compact tiles.
// With head*V-tile core splitting, each core handles only one tile, so scores
// are dead before that tile loads state and the two buffers may overlap.
uint32_t ComputeTmpBuffBytes(uint32_t vs, uint32_t dv, uint32_t chunkSize, uint32_t alignK,
                             bool allowScoresStateOverlap) {
  uint32_t avStepAligned = CeilAlign(vs, FP32_NUM_PER_BLOCK);
  uint32_t cs = chunkSize;
  uint32_t kTileBytes = cs * alignK * sizeof(float);         // chunkKFp32 + kCumdecayFp32
  uint32_t vTileBytes = cs * avStepAligned * sizeof(float);  // chunkVFp32 + chunkAttnOutFp32
  uint32_t tDecay = cs * cs * sizeof(float);                 // decayMaskFp32
  uint32_t tGcum = cs * sizeof(float);                       // gCumsumFp32
  uint32_t stateStrideK = alignK;
  uint32_t dotProductElem = (stateStrideK > cs) ? stateStrideK : cs;
  uint32_t deltaElem = (dotProductElem > avStepAligned) ? dotProductElem : avStepAligned;
  uint32_t tDelta = deltaElem * sizeof(float);                     // deltaFp32
  uint32_t tDotProduct = dotProductElem * sizeof(float);           // dotProductFp32
  uint32_t tExpGcum = cs * sizeof(float);                          // expGCumFp32
  uint32_t tBeta = tExpGcum;                                       // betaFp32
  uint32_t tScores = cs * cs * sizeof(float);                      // chunkScoresFp32 (attn matrix)
  uint32_t tState = stateStrideK * avStepAligned * sizeof(float);  // stateInFp32 [DK, vStep]
  bool overlapScoresState = vs >= dv || allowScoresStateOverlap;
  uint32_t tScoresState = overlapScoresState ? ((tScores > tState) ? tScores : tState) : (tScores + tState);
  return kPairedTileCount * kTileBytes + tDecay + kPairedTileCount * vTileBytes + tGcum + tDelta + tDotProduct +
         tExpGcum + tBeta + tScoresState;
}

// stateOutQueue bytes: max of the state tile and compact chunk output.
uint32_t ComputeOutQueueBytes(uint32_t vs, uint32_t stateStrideK, uint32_t chunkSize) {
  uint32_t avStepAligned = CeilAlign(vs, FP32_NUM_PER_BLOCK);
  uint32_t stateBytes = stateStrideK * avStepAligned * sizeof(uint16_t);
  uint32_t chunkBytes = chunkSize * avStepAligned * sizeof(uint16_t);
  return (stateBytes > chunkBytes) ? stateBytes : chunkBytes;
}

// Shape/window inputs of the UB budget solve below.
struct VStepShape {
  uint32_t dv;
  uint32_t chunkSize;
  uint32_t alignK;
  bool allowScoresStateOverlap;
};

// UB bytes one vStep candidate needs: tmp buffers plus the output queue.
uint64_t RequiredVStepBytes(const VStepShape &shape, uint32_t vStep) {
  const uint64_t tmpBytes = static_cast<uint64_t>(
    ComputeTmpBuffBytes(vStep, shape.dv, shape.chunkSize, shape.alignK, shape.allowScoresStateOverlap));
  return tmpBytes + ComputeOutQueueBytes(vStep, shape.alignK, shape.chunkSize);
}

// Buffer sizes derived from the selected vStep (returned for tiling/debug).
struct VStepBudget {
  uint32_t vStep;
  uint32_t tbufTotal;
  uint32_t outQueueMax;
  uint32_t restBytes;
};

// Find the largest vStep (FP32-block aligned, <= dv) whose tmpBuff + outQueue fits in UB.
bool SolveVStep(const VStepShape &shape, int64_t ubSize, uint32_t preferredVStep, VStepBudget &budget) {
  if (ubSize <= 0) {
    return false;
  }
  const uint64_t ubLimit = static_cast<uint64_t>(ubSize);
  uint32_t vStepVal = 0;
  // Prefer the regular Cube width even when Dv needs several tiles. This keeps
  // every full/tail tile on the same 64/80/96/128 fused implementation.
  if (preferredVStep != 0 && RequiredVStepBytes(shape, preferredVStep) <= ubLimit) {
    vStepVal = preferredVStep;
  }
  for (uint32_t vs = CeilAlign(shape.dv, FP16_NUM_PER_BLOCK); vStepVal == 0 && vs >= FP16_NUM_PER_BLOCK;
       vs -= FP16_NUM_PER_BLOCK) {
    if (RequiredVStepBytes(shape, vs) <= ubLimit) {
      vStepVal = vs;
    }
  }
  if (vStepVal == 0) {
    return false;
  }
  budget.vStep = vStepVal;
  budget.tbufTotal =
    ComputeTmpBuffBytes(vStepVal, shape.dv, shape.chunkSize, shape.alignK, shape.allowScoresStateOverlap);
  budget.outQueueMax = ComputeOutQueueBytes(vStepVal, shape.alignK, shape.chunkSize);
  budget.restBytes =
    (ubSize > static_cast<int64_t>(budget.outQueueMax)) ? static_cast<uint32_t>(ubSize - budget.outQueueMax) : 0;
  return true;
}

// Select the smallest compiled Cube tile that can hold Dk. The kernel pads
// the tail to this width, so this is a shape-range policy rather than a
// one-off specialization for a benchmark dimension.
uint32_t SelectCubeDk(uint32_t dk) {
  if (dk <= kSmallCubeDk) {
    return kSmallCubeDk;
  }
  if (dk <= kMidSmallCubeDk) {
    return kMidSmallCubeDk;
  }
  if (dk <= kMediumCubeDk) {
    return kMediumCubeDk;
  }
  if (dk <= kLargeCubeDk) {
    return kLargeCubeDk;
  }
  return 0;
}

// Scalar fields written into the device-visible tiling struct.
struct TilingFillArgs {
  const ShapeDims &dims;
  uint32_t aivNum;
  int64_t ubSize;
  uint32_t chunkSize;
  uint32_t numChunks;
  uint32_t padSize;
  float scaleValue;
  uint32_t vStepVal;
  uint32_t restBytes;
  bool hasGamma;
};

// Write the resolved scalar parameters into the device-visible tiling struct.
void FillTilingData(inner_cgdr_tiling_detail::InnerChunkGatedDeltaRuleTilingData *td, const TilingFillArgs &args) {
  td->vectorCoreNum = args.aivNum;
  td->ubCalSize = static_cast<uint32_t>(args.ubSize);
  td->ubRestBytes = args.restBytes;
  td->t = args.dims.t;
  td->hqk = args.dims.hqk;
  td->dk = args.dims.dk;
  td->hv = args.dims.hv;
  td->dv = args.dims.dv;
  td->chunkSize = args.chunkSize;
  td->numChunks = args.numChunks;
  td->b = args.dims.batch;
  td->padSize = args.padSize;
  td->hasGamma = args.hasGamma ? 1 : 0;
  td->scaleValue = args.scaleValue;
  td->vStep = args.vStepVal;
  td->debug = 0;
}

// Fields dumped by the optional stderr trace below.
struct LogTilingArgs {
  const ShapeDims &dims;
  uint32_t chunkSize;
  uint32_t numChunks;
  float scaleValue;
  int64_t ubSize;
  uint32_t vStepVal;
  uint32_t blockDim;
  uint32_t outQueueMax;
  uint32_t tbufTotal;
  uint32_t restBytes;
};

// Optional stderr dump, gated by CGDR_DEBUG_LOG=1. No-op otherwise.
void LogTiling(const LogTilingArgs &args) {
  const char *tilingDbg = std::getenv("CGDR_DEBUG_LOG");
  if (tilingDbg == nullptr || tilingDbg[0] != '1') {
    return;
  }
  fprintf(stderr,
          "InnerChunkGatedDeltaRule tiling: T=%u, chunkSize=%u, numChunks=%u, hqk=%u, dk=%u, hv=%u, dv=%u, "
          "scaleValue=%f, ubSize=%ld, vStep=%u, blockDim=%u, outQueue=%u, tbuf=%u, restBytes=%u\n",
          args.dims.t, args.chunkSize, args.numChunks, args.dims.hqk, args.dims.dk, args.dims.hv, args.dims.dv,
          args.scaleValue, args.ubSize, args.vStepVal, args.blockDim, args.outQueueMax, args.tbufTotal, args.restBytes);
  fflush(stderr);
}

static uint32_t InnerChunkGatedDeltaRuleTilingFunc(TilingContext *context) {
  uint32_t aivNum = 0;
  int64_t ubSize = 0;
  if (!GetPlatformInfo(context, aivNum, ubSize)) {
    return GRAPH_FAILED;
  }

  ShapeDims dims;
  if (!ParseShapeDims(context, dims)) {
    return GRAPH_FAILED;
  }
  // The output/state write-back moves whole 16-column tiles (dav_m200 has no DataCopyPad), so a Dv
  // that is not a multiple of 16 spills into the next value head's rows. Reject it on the host
  // instead of writing a neighbour's data.
  if (dims.dv % FP16_NUM_PER_BLOCK != 0) {
    return GRAPH_FAILED;
  }

  float scaleValueAttr = 1.0f;
  ParseAttrs(context, scaleValueAttr);
  uint32_t chunkSize = kDefaultChunkSize;
  bool hasGamma = HasGamma(context);

  // Pad T up to a multiple of chunkSize and pre-compute the FP16/FP32 block alignments.
  uint32_t padSize = (chunkSize - dims.t % chunkSize) % chunkSize;
  uint32_t numChunks = (dims.t + padSize) / chunkSize;
  uint32_t cubeDk = SelectCubeDk(dims.dk);
  uint32_t alignK = (cubeDk == 0) ? CeilAlign(dims.dk, FP16_NUM_PER_BLOCK) : cubeDk;

  // A V tile is an independent work item. Once the attention matrix has been
  // staged for its Cube product, the state tile can safely reuse the same UB
  // region, including when a head spans multiple V tiles.
  VStepShape vStepShape = {dims.dv, chunkSize, alignK, true};
  // Keep V and padded K on the same regular Cube tile. This enables the
  // fused path for every Dk in the 64/80/96/128 ranges, including non-aligned
  // dimensions whose valid tail is zero-padded by the kernel.
  uint32_t preferredVStep = cubeDk;
  VStepBudget vStepBudget = {};
  if (!SolveVStep(vStepShape, ubSize, preferredVStep, vStepBudget)) {
    return GRAPH_FAILED;
  }
  uint32_t vStepVal = vStepBudget.vStep;
  uint32_t restBytes = vStepBudget.restBytes;

  auto td = context->GetTilingData<inner_cgdr_tiling_detail::InnerChunkGatedDeltaRuleTilingData>();
  if (td == nullptr) {
    return GRAPH_FAILED;
  }
  FillTilingData(td,
                 {dims, aivNum, ubSize, chunkSize, numChunks, padSize, scaleValueAttr, vStepVal, restBytes, hasGamma});

  // One work item is one (batch, value-head, V-tile) tuple. V tiles write
  // disjoint output/state ranges, and exposing batch here also fills all cores
  // for small-head multi-batch inputs.
  uint32_t vTileCount = DivCeil(dims.dv, vStepVal);
  uint64_t totalWorkItems = static_cast<uint64_t>(dims.batch) * dims.hv * vTileCount;
  uint32_t workItems = (totalWorkItems > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(totalWorkItems);
  uint32_t blockDim = (workItems < aivNum) ? workItems : aivNum;
  if (blockDim == 0) {
    blockDim = kMinBlockDim;
  }
  context->SetBlockDim(blockDim);
  // Keep four compiled kernels for the 64/80/96/128 padded Cube tiles.
  // Shapes above 128 use the generic fallback in the 96-wide kernel class.
  uint32_t tilingKey = kTilingKeyDk96;
  if (cubeDk == kSmallCubeDk) {
    tilingKey = kTilingKeyDk64;
  } else if (cubeDk == kMidSmallCubeDk) {
    tilingKey = kTilingKeyDk80;
  } else if (cubeDk == kLargeCubeDk) {
    tilingKey = kTilingKeyDk128;
  }
  context->SetTilingKey(tilingKey);

  LogTiling({dims, chunkSize, numChunks, scaleValueAttr, ubSize, vStepVal, blockDim, vStepBudget.outQueueMax,
             vStepBudget.tbufTotal, restBytes});

  size_t *ws = context->GetWorkspaceSizes(kWorkspaceCount);
  if (ws != nullptr) {
    uint64_t workspaceStrideV = CeilAlign(dims.dv, FP32_NUM_PER_BLOCK);
    uint64_t stateWorkspaceBytes =
      static_cast<uint64_t>(dims.batch) * dims.hv * dims.dk * workspaceStrideV * sizeof(float);
    uint64_t requiredWorkspace = stateWorkspaceBytes + static_cast<uint64_t>(blockDim) * kRawMatmulStageBytesPerCore +
                                 static_cast<uint64_t>(blockDim) * kKeyCacheBytesPerCore;
    ws[0] = (requiredWorkspace > kWorkspaceBytes) ? requiredWorkspace : kWorkspaceBytes;
  }
  return GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_OPTILING(InnerChunkGatedDeltaRule)
  .Tiling(InnerChunkGatedDeltaRuleTilingFunc, sizeof(inner_cgdr_tiling_detail::InnerChunkGatedDeltaRuleTilingData));
