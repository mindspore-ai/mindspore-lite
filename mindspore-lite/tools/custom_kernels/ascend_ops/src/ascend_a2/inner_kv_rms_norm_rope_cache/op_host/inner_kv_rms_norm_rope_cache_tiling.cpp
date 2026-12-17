/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file inner_kv_rms_norm_rope_cache_tiling.cpp
 * @brief CANN-standard tiling entry for InnerKvRmsNormRopeCache.
 *
 * Shape contract (decode, GQA):
 *   qkv      : bf16, any rank, numel = qPart + 2*H*D (k block head-major)
 *   gamma    : bf16, numel D (raw RMSNorm scale weight)
 *   cos/sin  : bf16, numel D (duplicated-half full-length tables)
 *   index    : int64, numel 1 (write position)
 *   k_cache  : bf16 [1, H, L, D] (batch fixed to 1 — decode only)
 *   v_cache  : bf16 [1, H, L, D]
 *   D must be a power of two and a multiple of 16 (alignment + halving tree).
 */

#include "inner_kv_rms_norm_rope_cache_tiling.h"  // NOLINT(build/include_subdir)
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"

namespace {
constexpr uint32_t IDX_QKV = 0;
constexpr uint32_t IDX_GAMMA = 1;
constexpr uint32_t IDX_COS = 2;
constexpr uint32_t IDX_SIN = 3;
constexpr uint32_t IDX_INDEX = 4;
constexpr uint32_t IDX_KCACHE = 5;
constexpr uint32_t IDX_VCACHE = 6;

// k/v cache shape [batch, numHead, cacheLen, headDim] — dimension indexes.
constexpr size_t DIM_BATCH = 0;
constexpr size_t DIM_NUM_HEAD = 1;
constexpr size_t DIM_CACHE_LEN = 2;
constexpr size_t DIM_HEAD_DIM = 3;
constexpr size_t CACHE_RANK = 4;

constexpr int64_t DECODE_BATCH_SIZE = 1;  // decode only: batch fixed to 1
constexpr int64_t D_MIN = 16;
constexpr int64_t D_MAX = 512;
constexpr int64_t HEAD_DIM_ALIGN = 16;         // multiple of 16 bf16 elements (32B alignment)
constexpr int64_t KV_BLOCKS = 2;               // k + v blocks at the qkv tail
constexpr int64_t ROWS_PER_CORE_TARGET = 128;  // ~128 rows per core
constexpr int64_t TILE_BYTES_MAX = 32 * 1024;  // per copy tile in UB
constexpr int64_t TILE_ROWS_CAP = 256;
constexpr int64_t BF16_BYTES = 2;  // bytes per bf16 element

static inline int64_t CeilDivI64(int64_t a, int64_t b) { return (a + b - 1) / b; }

static inline int64_t ShapeNumel(const gert::Shape &shape) {
  int64_t numel = 1;
  for (size_t i = 0; i < shape.GetDimNum(); i++) {
    numel *= shape.GetDim(i);
  }
  return numel;
}

static inline bool IsPowerOfTwo(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }
}  // namespace

namespace Ops {
namespace NN {
namespace InnerKvRope {

void InnerKvRmsNormRopeCacheTiling::InitCompileInfo() {
  if (context_ == nullptr) {
    return;
  }
  auto platformInfoPtr = context_->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
  compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
}

ge::graphStatus InnerKvRmsNormRopeCacheTiling::CheckContext() {
  if (context_ == nullptr) {
    return ge::GRAPH_FAILED;
  }
  for (uint32_t i = IDX_QKV; i <= IDX_VCACHE; i++) {
    if (context_->GetInputShape(i) == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}

bool InnerKvRmsNormRopeCacheTiling::ParseCacheShape() {
  // Cache shape drives everything: [1, H, L, D].
  const auto &kShape = context_->GetInputShape(IDX_KCACHE)->GetStorageShape();
  const auto &vShape = context_->GetInputShape(IDX_VCACHE)->GetStorageShape();
  if (kShape.GetDimNum() != CACHE_RANK || vShape.GetDimNum() != CACHE_RANK) {
    return false;  // caches must be rank 4
  }
  if (kShape.GetDim(DIM_BATCH) != DECODE_BATCH_SIZE) {
    return false;  // decode only: batch 1
  }
  for (size_t i = DIM_NUM_HEAD; i < CACHE_RANK; i++) {
    if (kShape.GetDim(i) != vShape.GetDim(i)) {
      return false;  // k/v cache layouts must match
    }
  }
  inputParams_.numHead = kShape.GetDim(DIM_NUM_HEAD);
  inputParams_.cacheLen = kShape.GetDim(DIM_CACHE_LEN);
  inputParams_.headDim = kShape.GetDim(DIM_HEAD_DIM);
  const int64_t H = inputParams_.numHead;
  const int64_t L = inputParams_.cacheLen;
  const int64_t D = inputParams_.headDim;
  if (H < 1 || L < 1) {
    return false;
  }
  if (D < D_MIN || D > D_MAX || (D % HEAD_DIM_ALIGN) != 0 || !IsPowerOfTwo(D)) {
    return false;  // alignment + halving tree constraint
  }
  return true;
}

bool InnerKvRmsNormRopeCacheTiling::ParseQkvShape() {
  // qkv: flat numel; k block starts at numel - 2*H*D.
  const int64_t kvSpan = KV_BLOCKS * inputParams_.numHead * inputParams_.headDim;
  inputParams_.qkvNumel = ShapeNumel(context_->GetInputShape(IDX_QKV)->GetStorageShape());
  inputParams_.kvOffset = inputParams_.qkvNumel - kvSpan;
  return inputParams_.kvOffset >= 0;
}

bool InnerKvRmsNormRopeCacheTiling::CheckVectorInputs() {
  // gamma / cos / sin / index sizes.
  const int64_t D = inputParams_.headDim;
  const bool tablesOk = ShapeNumel(context_->GetInputShape(IDX_GAMMA)->GetStorageShape()) == D &&
                        ShapeNumel(context_->GetInputShape(IDX_COS)->GetStorageShape()) == D &&
                        ShapeNumel(context_->GetInputShape(IDX_SIN)->GetStorageShape()) == D;
  return tablesOk && ShapeNumel(context_->GetInputShape(IDX_INDEX)->GetStorageShape()) == 1;
}

ge::graphStatus InnerKvRmsNormRopeCacheTiling::ReadIndexDtype() {
  // index dtype: int32 (mslite pipeline downgrades int64 graph inputs) or int64.
  const auto *indexTd = context_->GetInputDesc(IDX_INDEX);
  if (indexTd == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType indexDtype = indexTd->GetDataType();
  if (indexDtype != ge::DT_INT32 && indexDtype != ge::DT_INT64) {
    return ge::GRAPH_FAILED;
  }
  inputParams_.indexIsInt32 = (indexDtype == ge::DT_INT32) ? 1 : 0;
  return ge::GRAPH_SUCCESS;
}

void InnerKvRmsNormRopeCacheTiling::ReadEpsilon() {
  // epsilon attr (index 0 — IR attr order; default 1e-6 from the def).
  const float *epsilonPtr = context_->GetAttrs()->GetAttrPointer<float>(0);
  inputParams_.epsilon = (epsilonPtr != nullptr) ? *epsilonPtr : 1e-6f;
}

ge::graphStatus InnerKvRmsNormRopeCacheTiling::GetShapeAttrsInfo() {
  tilingDataSize_ = sizeof(InnerKv::InnerKvRmsNormRopeCacheTilingData);
  if (inputParams_.initFlag) {
    return ge::GRAPH_SUCCESS;
  }
  if (CheckContext() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (!ParseCacheShape() || !ParseQkvShape() || !CheckVectorInputs()) {
    return ge::GRAPH_FAILED;
  }
  if (ReadIndexDtype() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  ReadEpsilon();

  inputParams_.initFlag = true;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerKvRmsNormRopeCacheTiling::DoOpTiling() {
  const int64_t H = inputParams_.numHead;
  const int64_t L = inputParams_.cacheLen;
  const int64_t D = inputParams_.headDim;
  const int64_t totalRows = H * L;

  // Cores: ~128 flat rows per core, capped by available AI cores.
  int64_t blockDim = CeilDivI64(totalRows, ROWS_PER_CORE_TARGET);
  int64_t aicNum = static_cast<int64_t>(compileInfo_.aicNum);
  if (aicNum < 1) {
    aicNum = 1;
  }
  if (blockDim > aicNum) {
    blockDim = aicNum;
  }
  if (blockDim < 1) {
    blockDim = 1;
  }
  const int64_t rowsPerCore = CeilDivI64(totalRows, blockDim);

  // Copy tile: rows * D * 2 bytes <= 32KB (double buffered -> <= 64KB UB),
  // plus the small compute buffer; all well under the 192KB UB budget.
  int64_t tileRows = TILE_BYTES_MAX / (D * BF16_BYTES);
  if (tileRows > TILE_ROWS_CAP) {
    tileRows = TILE_ROWS_CAP;
  }
  if (tileRows > rowsPerCore) {
    tileRows = rowsPerCore;
  }
  if (tileRows < 1) {
    tileRows = 1;
  }

  tilingData_.numHead = H;
  tilingData_.cacheLen = L;
  tilingData_.headDim = D;
  tilingData_.kvOffset = inputParams_.kvOffset;
  tilingData_.totalRows = totalRows;
  tilingData_.rowsPerCore = rowsPerCore;
  tilingData_.tileRows = tileRows;
  tilingData_.indexIsInt32 = inputParams_.indexIsInt32;
  tilingData_.reciprocal = 1.0f / static_cast<float>(D);
  tilingData_.epsilon = inputParams_.epsilon;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerKvRmsNormRopeCacheTiling::PostTiling() {
  const int64_t totalRows = tilingData_.totalRows;
  int64_t blockDim = CeilDivI64(totalRows, tilingData_.rowsPerCore);
  if (blockDim < 1) {
    blockDim = 1;
  }
  context_->SetBlockDim(static_cast<uint32_t>(blockDim));
  // Exclusive-core schedule mode, same as the other vendor MIX ops (chunk uses
  // batchMode=1; needed by the runtime's inter-core sync setup for MIX tasks).
  if (context_->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                         static_cast<void *>(&tilingData_), tilingDataSize_);
  if (ret != EOK) {
    return ge::GRAPH_FAILED;
  }
  context_->GetRawTilingData()->SetDataSize(tilingDataSize_);

  // MIX binaries (intercoreSync=1) launched through the aclnn/GE executor need
  // the fixed 16MB system-workspace region at the start of workspace[0]; with
  // size 0 the task launches (ret=0) but never completes (sync hangs, 0% util).
  // chunk_gated_delta_rule carries the same SYS_WORKSPACE_SIZE floor. The
  // kernel itself needs no user scratch (single-writer rows).
  constexpr int64_t SYS_WORKSPACE_SIZE = 16777216;
  size_t *workspaces = context_->GetWorkspaceSizes(1);
  workspaces[0] = static_cast<size_t>(SYS_WORKSPACE_SIZE);
  return ge::GRAPH_SUCCESS;
}

// ── CANN-standard tiling entry point ──
static ge::graphStatus InnerKvRmsNormRopeCacheTilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  InnerKvRmsNormRopeCacheTiling tiling(context);
  if (tiling.GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (tiling.DoOpTiling() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (tiling.PostTiling() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

// cppcheck-suppress constParameterCallback ; the TilingParse callback signature fixes the non-const context.
static ge::graphStatus TilingParseForInnerKvRmsNormRopeCache(gert::TilingParseContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InnerKvRmsNormRopeCache)
  .Tiling(InnerKvRmsNormRopeCacheTilingFunc)
  .TilingParse<InnerKvCompileInfo>(TilingParseForInnerKvRmsNormRopeCache);

}  // namespace InnerKvRope
}  // namespace NN
}  // namespace Ops
