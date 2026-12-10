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

/* fused_rms_norm_gated_mul_tiling.cpp Host tiling implementation for FusedRmsNormGatedMul. */

#include "fused_rms_norm_gated_mul_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr size_t INPUT_DESC_NUM = 3;            // x, weight, gate
constexpr size_t OUTPUT_DESC_NUM = 1;           // y
constexpr int64_t ALIGN8 = 8;                   // fp32 32B block / Brcb granularity
constexpr int64_t ALIGN64 = 64;                 // fp32 vector repeat width
constexpr int64_t MAX_REP_STRIDE_BLOCKS = 255;  // rep-stride fields are uint8_t blocks
constexpr size_t EPSILON_ATTR_IDX = 0;
constexpr float EPSILON_DEFAULT = 1e-6F;

// UB bytes the kernel allocates for one block of `br` padded rows (`dPad` lanes each); must
// mirror fused_rms_norm_gated_mul.cpp exactly (queues + full-block fp32 buffers + scratch).
int64_t BlockUbBytes(int64_t br, int64_t dPad) {
  const int64_t elem = br * dPad;
  const int64_t inQueues = 2 * tiling_detail::kGatedNormInDepth * elem * static_cast<int64_t>(sizeof(uint16_t));
  const int64_t outQueue = tiling_detail::kGatedNormOutDepth * elem * static_cast<int64_t>(sizeof(uint16_t));
  const int64_t fp32Bufs = tiling_detail::kGatedNormFp32Bufs * elem * static_cast<int64_t>(sizeof(float));
  const int64_t rowAcc = br * tiling_detail::kGatedNormRepeatFp32 * static_cast<int64_t>(sizeof(float));
  const int64_t rstd8 = br * tiling_detail::kGatedNormBlkFp32 * static_cast<int64_t>(sizeof(float));
  const int64_t fixed = 2 * tiling_detail::kGatedNormRepeatFp32 * static_cast<int64_t>(sizeof(float));
  const int64_t weight = dPad * static_cast<int64_t>(sizeof(uint16_t));  // fp16 weight only
  return inQueues + outQueue + fp32Bufs + rowAcc + rstd8 + fixed + weight;
}

// Largest block row count (multiple of 8, <= kGatedNormMaxRows) whose UB block fits.
int64_t PickBlockRows(int64_t dPad) {
  const int64_t budget = tiling_detail::kGatedNormUbBytes - tiling_detail::kGatedNormUbReserve;
  for (int64_t br = tiling_detail::kGatedNormMaxRows; br >= tiling_detail::kGatedNormMinRows; br -= ALIGN8) {
    if (BlockUbBytes(br, dPad) <= budget) {
      return br;
    }
  }
  return 0;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  auto shapeX = context->GetInputShape(0);
  auto shapeW = context->GetInputShape(1);
  auto shapeG = context->GetInputShape(2);
  if (shapeX == nullptr || shapeW == nullptr || shapeG == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &xO = shapeX->GetOriginShape();
  const auto &wO = shapeW->GetOriginShape();
  const auto &gO = shapeG->GetOriginShape();

  const size_t rank = xO.GetDimNum();
  if (rank < 1 || wO.GetDimNum() != 1 || gO.GetDimNum() != rank) {
    return ge::GRAPH_FAILED;
  }
  // x/gate: [*, d] with the last dim normalized; gate must have exactly x's shape.
  int64_t rows = 1;
  for (size_t i = 0; i + 1 < rank; ++i) {
    if (xO.GetDim(i) < 0 || xO.GetDim(i) != gO.GetDim(i)) {
      return ge::GRAPH_FAILED;
    }
    rows *= xO.GetDim(i);
  }
  const int64_t d = xO.GetDim(rank - 1);
  if (d < ALIGN8 || d % ALIGN8 != 0) {
    return ge::GRAPH_FAILED;
  }
  if (gO.GetDim(rank - 1) != d) {
    return ge::GRAPH_FAILED;
  }
  if (wO.GetDim(0) != d) {
    return ge::GRAPH_FAILED;
  }
  // rows == 0 is a legal empty tensor: the kernel returns immediately on every core, so the
  // graph produces empty outputs instead of failing (dynamic batch/seq can degrade to 0).

  // Padded UB row: whole 64-lane chunks per row so the reduce/broadcast are block-wide.
  const int64_t dPad = (d + ALIGN64 - 1) / ALIGN64 * ALIGN64;
  const int64_t rowBlocks = dPad / ALIGN8;
  if (rowBlocks > MAX_REP_STRIDE_BLOCKS) {
    return ge::GRAPH_FAILED;
  }
  const int64_t blockRows = PickBlockRows(dPad);
  if (blockRows == 0) {
    return ge::GRAPH_FAILED;  // d too large for the 192KB AIV UB even at 8 rows
  }

  // All three inputs and the output must be the same fp16 (the kernel has one instantiation).
  for (size_t i = 0; i < INPUT_DESC_NUM; i++) {
    auto desc = context->GetInputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
      return ge::GRAPH_FAILED;
    }
  }
  for (size_t i = 0; i < OUTPUT_DESC_NUM; i++) {
    auto desc = context->GetOutputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
      return ge::GRAPH_FAILED;
    }
  }

  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  uint64_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aivNum == 0) {
    return ge::GRAPH_FAILED;
  }
  // An empty tensor still needs one block: SetBlockDim(0) is invalid, and the kernel's
  // start >= rows check exits before touching GM.
  const int64_t rowCores = static_cast<int64_t>(aivNum) < rows ? static_cast<int64_t>(aivNum) : rows;
  const int64_t usedCoreNum = rows == 0 ? 1 : rowCores;

  auto td = context->GetTilingData<tiling_detail::FusedRmsNormGatedMulTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  td->rows = rows;
  td->d = d;
  td->dPad = dPad;
  td->rowsPerCore = rows == 0 ? 0 : (rows + usedCoreNum - 1) / usedCoreNum;
  td->blockRows = blockRows;
  td->fullChunks = dPad / ALIGN64;
  td->invD = static_cast<float>(1.0 / static_cast<double>(d));
  float epsilon = EPSILON_DEFAULT;
  const auto attrs = context->GetAttrs();
  if (attrs != nullptr) {
    const auto epsilonPtr = attrs->GetAttrPointer<float>(EPSILON_ATTR_IDX);
    if (epsilonPtr != nullptr) {
      epsilon = *epsilonPtr;
    }
  }
  td->epsilon = epsilon;

  context->SetTilingKey(0);
  context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaces[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus FusedRmsNormGatedMulTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(FusedRmsNormGatedMul)
  .Tiling(FusedRmsNormGatedMulTilingFunc, sizeof(tiling_detail::FusedRmsNormGatedMulTilingData));

}  // namespace optiling
