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

/* inner_hyperconn_group_norm_tiling.cpp Host tiling implementation for InnerHyperconnGroupNorm. */

#include "inner_hyperconn_group_norm_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

using inner_hyperconn_group_norm_tiling_detail::HGN_ALIGN_LANES;
using inner_hyperconn_group_norm_tiling_detail::HGN_BF16_BYTES;
using inner_hyperconn_group_norm_tiling_detail::HGN_BRCB_BLK;
using inner_hyperconn_group_norm_tiling_detail::HGN_FP32_BYTES;
using inner_hyperconn_group_norm_tiling_detail::HGN_MAX_ROWS_PER_CORE;
using inner_hyperconn_group_norm_tiling_detail::HGN_MAX_STREAMS;
using inner_hyperconn_group_norm_tiling_detail::HGN_ONES_LANES;

namespace {
constexpr size_t HGN_INPUT_NUM = 2;   // hyper_input, gamma
constexpr size_t HGN_OUTPUT_NUM = 1;  // normed
constexpr size_t IDX_IN_HYPER_INPUT = 0;
constexpr size_t IDX_IN_GAMMA = 1;
constexpr size_t ATTR_IDX_GROUP_SIZE = 0;
constexpr size_t ATTR_IDX_EPS = 1;
constexpr int64_t HGN_UB_SLACK = 1024;  // alignment + Level-0 API scratch slack

// Host-side mirror of the kernel's UB layout (bytes). Every layout constant is
// shared through inner_hyperconn_group_norm_tiling_data.h so this budget and
// InitScratch in inner_hyperconn_group_norm.cpp cannot drift apart. The fixed
// part is gammaB [cols] bf16 + gammaF [cols] fp32 + onesV [HGN_ONES_LANES] +
// rstdPacked [ns + HGN_BRCB_BLK] fp32 + rstdFill [ns*HGN_BRCB_BLK^2] fp32 +
// slack; every row adds xB [cols] bf16 (reused as out staging) + xF [cols]
// fp32 + sq [groupSize] fp32.
int64_t HgnFixedUbBytes(int64_t cols, int64_t ns) {
  return cols * HGN_FP32_BYTES + cols * HGN_BF16_BYTES + (HGN_ONES_LANES + ns + HGN_BRCB_BLK) * HGN_FP32_BYTES +
         ns * HGN_BRCB_BLK * HGN_BRCB_BLK * HGN_FP32_BYTES + HGN_UB_SLACK;
}

int64_t HgnPerRowUbBytes(int64_t cols, int64_t groupSize) {
  return cols * HGN_BF16_BYTES + cols * HGN_FP32_BYTES + groupSize * HGN_FP32_BYTES;
}

int64_t HgnAlignUp(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeX = context->GetInputShape(IDX_IN_HYPER_INPUT);
  auto shapeGamma = context->GetInputShape(IDX_IN_GAMMA);
  if (shapeX == nullptr || shapeGamma == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape &xO = shapeX->GetOriginShape();
  const int64_t dimNum = xO.GetDimNum();
  if (dimNum < 1) {
    return ge::GRAPH_FAILED;
  }
  const int64_t cols = xO.GetDim(dimNum - 1);
  int64_t rows = 1;
  for (int64_t i = 0; i < dimNum - 1; i++) {
    if (xO.GetDim(i) < 0) {
      return ge::GRAPH_FAILED;  // concrete-shape kernel: leading dims must be known
    }
    rows *= xO.GetDim(i);
  }
  if (rows < 1 || cols < 1) {
    return ge::GRAPH_FAILED;
  }

  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t *gsPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_GROUP_SIZE);
  const float *epsPtr = attrs->GetAttrPointer<float>(ATTR_IDX_EPS);
  if (gsPtr == nullptr || *gsPtr < HGN_ALIGN_LANES || cols % *gsPtr != 0 || *gsPtr % HGN_ALIGN_LANES != 0) {
    return ge::GRAPH_FAILED;  // reduce runs on 64-lane fp32 windows per stream
  }
  const int64_t groupSize = *gsPtr;
  const int64_t ns = cols / groupSize;
  if (ns > HGN_MAX_STREAMS) {
    return ge::GRAPH_FAILED;  // Brcb repeatTime (uint8) and fixed UB scale with numStreams
  }
  const float eps = epsPtr != nullptr ? *epsPtr : 1e-6F;

  for (size_t i = 0; i < HGN_INPUT_NUM; i++) {
    auto desc = context->GetInputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_BF16) {
      return ge::GRAPH_FAILED;
    }
  }
  auto descOut = context->GetOutputDesc(HGN_OUTPUT_NUM - 1);
  if (descOut == nullptr || descOut->GetDataType() != ge::DT_BF16) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape &gammaO = shapeGamma->GetOriginShape();
  if (gammaO.GetDimNum() != 1 || gammaO.GetDim(0) != cols) {
    return ge::GRAPH_FAILED;  // per-stream gamma concatenated: [cols] bf16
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
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

  const int64_t fixedUb = HgnFixedUbBytes(cols, ns);
  const int64_t perRowUb = HgnPerRowUbBytes(cols, groupSize);
  if (fixedUb + perRowUb > static_cast<int64_t>(ubSize)) {
    return ge::GRAPH_FAILED;  // group width too large for UB even with one row per core
  }
  int64_t rowsPerCore = (static_cast<int64_t>(ubSize) - fixedUb) / perRowUb;
  rowsPerCore = rowsPerCore > HGN_MAX_ROWS_PER_CORE ? HGN_MAX_ROWS_PER_CORE : rowsPerCore;
  if (rowsPerCore < 1) {
    return ge::GRAPH_FAILED;
  }

  const int64_t nBlocks = HgnAlignUp(rows, rowsPerCore) / rowsPerCore;
  int64_t usedCoreNum = static_cast<int64_t>(aivNum);
  if (nBlocks < usedCoreNum) {
    usedCoreNum = nBlocks;
  }

  auto td = context->GetTilingData<inner_hyperconn_group_norm_tiling_detail::InnerHyperconnGroupNormTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  td->rows = rows;
  td->cols = cols;
  td->groupSize = groupSize;
  td->numStreams = ns;
  td->rowsPerCore = rowsPerCore;
  td->usedCoreNum = usedCoreNum;
  td->eps = eps;
  td->avgFactor = 1.0F / static_cast<float>(groupSize);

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

ge::graphStatus InnerHyperconnGroupNormTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(InnerHyperconnGroupNorm)
  .Tiling(InnerHyperconnGroupNormTilingFunc,
          sizeof(inner_hyperconn_group_norm_tiling_detail::InnerHyperconnGroupNormTilingData));

}  // namespace optiling
