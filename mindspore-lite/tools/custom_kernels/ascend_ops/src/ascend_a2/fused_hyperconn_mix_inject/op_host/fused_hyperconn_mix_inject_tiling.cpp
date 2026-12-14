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

/* fused_hyperconn_mix_inject_tiling.cpp Host tiling implementation for FusedHyperconnMixInject. */

#include "fused_hyperconn_mix_inject_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr size_t HMI_INPUT_NUM = 5;
constexpr size_t HMI_OUTPUT_NUM = 2;
constexpr size_t IDX_IN_NORMED = 0;
constexpr size_t IDX_IN_MIX_GATE = 1;
constexpr size_t IDX_IN_INJECT_LOGITS = 2;
constexpr size_t IDX_IN_BLOCK_OUT = 3;
constexpr size_t IDX_IN_HYPER_INPUT = 4;
constexpr size_t ATTR_IDX_WITH_INJECT = 0;
constexpr size_t ATTR_IDX_WITH_MIX = 1;

using fused_hyperconn_mix_inject_tiling_detail::HMI_BYTES_BF16;
using fused_hyperconn_mix_inject_tiling_detail::HMI_BYTES_F32;
using fused_hyperconn_mix_inject_tiling_detail::HMI_INJ_PAD;
using fused_hyperconn_mix_inject_tiling_detail::HMI_ONES_LANES;
using fused_hyperconn_mix_inject_tiling_detail::HMI_UB_SLACK;
using fused_hyperconn_mix_inject_tiling_detail::HMI_VEC_LANES;

// Host-side mirror of the kernel's UB layout (bytes); must stay in sync with
// InitScratch in fused_hyperconn_mix_inject.cpp (device side).
//   fixed: onesV [64] fp32 + injBpad [rowsPerCore*ns + pad] bf16
//          + injF [ns+pad] fp32 + injPackedBf [ns+pad] bf16
//          + injFillF [ns*64] fp32 + slack
//   per row (shared buffers noted)
//     normedB/newB [cols] bf16, mixB/hyperB [cols] bf16, mixF [cols] fp32,
//     sigF [hs] fp32, sigB [hs] bf16, prodBf [hs] bf16, accF [hs] fp32,
//     mixOutB/blockB [hs] bf16, blockF [hs] fp32
int64_t HmiFixedUbBytes(int64_t ns, int64_t rowsPerCore) {
  return HMI_ONES_LANES * HMI_BYTES_F32 + (rowsPerCore * ns + HMI_ONES_LANES) * HMI_BYTES_BF16 +
         (ns + HMI_INJ_PAD) * HMI_BYTES_F32 + (ns + HMI_INJ_PAD) * HMI_BYTES_BF16 + ns * HMI_VEC_LANES * HMI_BYTES_F32 +
         HMI_UB_SLACK;
}

int64_t HmiPerRowUbBytes(int64_t cols, int64_t hs) {
  return cols * HMI_BYTES_BF16 + cols * HMI_BYTES_BF16 + cols * HMI_BYTES_F32 + hs * HMI_BYTES_F32 +
         hs * HMI_BYTES_BF16 + hs * HMI_BYTES_BF16 + hs * HMI_BYTES_F32 + hs * HMI_BYTES_BF16 + hs * HMI_BYTES_F32;
}

int64_t HmiAlignUp(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeNormed = context->GetInputShape(IDX_IN_NORMED);
  auto shapeMix = context->GetInputShape(IDX_IN_MIX_GATE);
  auto shapeLogits = context->GetInputShape(IDX_IN_INJECT_LOGITS);
  if (shapeNormed == nullptr || shapeMix == nullptr || shapeLogits == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const bool *withInjectPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_WITH_INJECT);
  const int64_t withInject = (withInjectPtr == nullptr || *withInjectPtr) ? 1 : 0;
  const bool *withMixPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_WITH_MIX);
  const int64_t withMix = (withMixPtr == nullptr || *withMixPtr) ? 1 : 0;
  if (withInject == 0 && withMix == 0) {
    return ge::GRAPH_FAILED;  // at least one output phase must be enabled
  }

  const gert::Shape &normedO = shapeNormed->GetOriginShape();
  const gert::Shape &mixO = shapeMix->GetOriginShape();
  const gert::Shape &logitsO = shapeLogits->GetOriginShape();
  const int64_t dimNum = normedO.GetDimNum();
  if (dimNum < 1 || mixO.GetDimNum() != dimNum || logitsO.GetDimNum() < 1) {
    return ge::GRAPH_FAILED;
  }
  const int64_t cols = normedO.GetDim(dimNum - 1);
  const int64_t ns = logitsO.GetDim(logitsO.GetDimNum() - 1);
  int64_t rows = 1;
  for (int64_t i = 0; i < dimNum - 1; i++) {
    if (normedO.GetDim(i) < 0 || mixO.GetDim(i) < 0) {
      return ge::GRAPH_FAILED;  // concrete-shape kernel: leading dims must be known
    }
    rows *= normedO.GetDim(i);
  }
  if (rows < 1 || cols < 1 || ns < 1 || ns > fused_hyperconn_mix_inject_tiling_detail::HMI_MAX_STREAMS ||
      cols % ns != 0 || mixO.GetDim(dimNum - 1) != cols) {
    return ge::GRAPH_FAILED;
  }
  if (withMix == 1) {
    // mix_gate is consumed row-for-row against normed; a different leading
    // extent would index past the tensor (or read stale rows).
    for (int64_t i = 0; i < dimNum - 1; i++) {
      if (mixO.GetDim(i) != normedO.GetDim(i)) {
        return ge::GRAPH_FAILED;
      }
    }
  }
  const int64_t hs = cols / ns;
  if (hs % fused_hyperconn_mix_inject_tiling_detail::HMI_ALIGN_LANES != 0) {
    return ge::GRAPH_FAILED;  // per-stream vector windows are 64-lane aligned
  }
  if (withInject == 1) {
    // inject_logits is staged as [rows, ns]; its leading extent must match.
    if (logitsO.GetDimNum() != dimNum) {
      return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < dimNum - 1; i++) {
      if (logitsO.GetDim(i) != normedO.GetDim(i)) {
        return ge::GRAPH_FAILED;
      }
    }
    auto shapeBlock = context->GetInputShape(IDX_IN_BLOCK_OUT);
    auto shapeHyper = context->GetInputShape(IDX_IN_HYPER_INPUT);
    if (shapeBlock == nullptr || shapeHyper == nullptr) {
      return ge::GRAPH_FAILED;
    }
    const gert::Shape &blockO = shapeBlock->GetOriginShape();
    const gert::Shape &hyperO = shapeHyper->GetOriginShape();
    if (blockO.GetDimNum() != dimNum || hyperO.GetDimNum() != dimNum || blockO.GetDim(dimNum - 1) != hs ||
        hyperO.GetDim(dimNum - 1) != cols) {
      return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < dimNum - 1; i++) {
      if (blockO.GetDim(i) != normedO.GetDim(i) || hyperO.GetDim(i) != normedO.GetDim(i)) {
        return ge::GRAPH_FAILED;
      }
    }
  }

  for (size_t i = 0; i < HMI_INPUT_NUM; i++) {
    auto desc = context->GetInputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_BF16) {
      return ge::GRAPH_FAILED;
    }
  }
  for (size_t i = 0; i < HMI_OUTPUT_NUM; i++) {
    auto desc = context->GetOutputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_BF16) {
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
  uint64_t ubSize = 0;
  // GetCoreMemSize returns void in CANN 9.2 (platform_ascendc.h), so a failure
  // can only be observed as an unreported (zero) size.
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  if (ubSize == 0) {
    return ge::GRAPH_FAILED;
  }

  constexpr int64_t maxRowsPerCore = fused_hyperconn_mix_inject_tiling_detail::HMI_MAX_ROWS_PER_CORE;
  const int64_t fixedUb = HmiFixedUbBytes(ns, maxRowsPerCore);
  const int64_t perRowUb = HmiPerRowUbBytes(cols, hs);
  // This bound also guarantees ubSize - fixedUb >= perRowUb (> 0), so the
  // quotient below is always >= 1; only the maxRowsPerCore cap lowers it.
  if (fixedUb + perRowUb > static_cast<int64_t>(ubSize)) {
    return ge::GRAPH_FAILED;  // stream width too large for UB even with one row per core
  }
  int64_t rowsPerCore = (static_cast<int64_t>(ubSize) - fixedUb) / perRowUb;
  rowsPerCore = rowsPerCore > maxRowsPerCore ? maxRowsPerCore : rowsPerCore;

  const int64_t nBlocks = HmiAlignUp(rows, rowsPerCore) / rowsPerCore;
  int64_t usedCoreNum = static_cast<int64_t>(aivNum);
  if (nBlocks < usedCoreNum) {
    usedCoreNum = nBlocks;
  }

  auto td = context->GetTilingData<fused_hyperconn_mix_inject_tiling_detail::FusedHyperconnMixInjectTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  td->rows = rows;
  td->cols = cols;
  td->hiddenSize = hs;
  td->numStreams = ns;
  td->rowsPerCore = rowsPerCore;
  td->usedCoreNum = usedCoreNum;
  td->withInject = withInject;
  td->withMix = withMix;
  td->avgFactor = 1.0F / static_cast<float>(ns);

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

ge::graphStatus FusedHyperconnMixInjectTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(FusedHyperconnMixInject)
  .Tiling(FusedHyperconnMixInjectTilingFunc,
          sizeof(fused_hyperconn_mix_inject_tiling_detail::FusedHyperconnMixInjectTilingData));

}  // namespace optiling
