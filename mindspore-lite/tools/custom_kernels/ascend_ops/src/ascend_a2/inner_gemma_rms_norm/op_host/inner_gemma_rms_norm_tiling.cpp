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

/*!
 * \file inner_gemma_rms_norm_tiling.cpp
 * \brief Host tiling implementation for InnerGemmaRmsNorm (A2 / arch22).
 *
 * H is capped at 4096: the second reduce stage folds the ceil(H / 64) fp32 partial sums of the
 * first stage in ONE whole-reduce repeat, whose mask cannot exceed one repeat (64 lanes). H must
 * be a multiple of 8 so the fp32 working rows (and the zeroed reduce tail at offset H) stay 32B
 * aligned; H need not be 64-aligned because row I/O goes through DataCopyPad.
 */

#include "inner_gemma_rms_norm_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr int64_t RANK_MIN = 1;        // x1/x2 may be any rank >= 1 (leading dims flatten to rows)
constexpr int64_t RANK_GAMMA = 1;      // gamma must be [H]
constexpr int64_t RANK_RSTD = 1;       // rstd is [rows]
constexpr int64_t REDUCE_REPEAT = 64;  // fp32 elements covered by one whole-reduce repeat
constexpr int64_t H_MAX = 4096;        // stage-2 folds all <= 64 partials in one repeat
constexpr int64_t H_ALIGN = 8;         // h % 8 == 0 keeps fp32 rows 32B aligned
constexpr float EPSILON_DEFAULT = 1e-6F;
}  // namespace

ge::graphStatus InnerGemmaRmsNormTiling::ParseAndCheck() {
  auto x1ShapePtr = context_->GetInputShape(X1_IDX);
  auto x2ShapePtr = context_->GetInputShape(X2_IDX);
  auto gammaShapePtr = context_->GetInputShape(GAMMA_IDX);
  auto yShapePtr = context_->GetOutputShape(Y_IDX);
  auto sumShapePtr = context_->GetOutputShape(SUM_IDX);
  auto rstdShapePtr = context_->GetOutputShape(RSTD_IDX);
  if (x1ShapePtr == nullptr || x2ShapePtr == nullptr || gammaShapePtr == nullptr || yShapePtr == nullptr ||
      sumShapePtr == nullptr || rstdShapePtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &x1Shape = x1ShapePtr->GetOriginShape();
  const auto &x2Shape = x2ShapePtr->GetOriginShape();
  const auto &gammaShape = gammaShapePtr->GetOriginShape();
  const auto &yShape = yShapePtr->GetOriginShape();
  const auto &sumShape = sumShapePtr->GetOriginShape();
  const auto &rstdShape = rstdShapePtr->GetOriginShape();

  if (x1Shape.GetDimNum() < RANK_MIN || gammaShape.GetDimNum() != RANK_GAMMA || rstdShape.GetDimNum() != RANK_RSTD) {
    return ge::GRAPH_FAILED;
  }
  // Both residual operands are the same carried hidden state (pure sites pass x1 twice); both
  // outputs follow x1.
  if (x1Shape != x2Shape || yShape != x1Shape || sumShape != x1Shape) {
    return ge::GRAPH_FAILED;
  }

  const int64_t h = x1Shape.GetDim(x1Shape.GetDimNum() - 1);
  if (h <= 0 || h > H_MAX || h % H_ALIGN != 0) {
    return ge::GRAPH_FAILED;
  }
  if (gammaShape.GetDim(0) != h) {
    return ge::GRAPH_FAILED;
  }

  int64_t rows = 1;
  for (size_t i = 0; i + 1 < x1Shape.GetDimNum(); ++i) {
    const int64_t d = x1Shape.GetDim(i);
    if (d <= 0 || rows > INT64_MAX / d) {
      // Leading dims must be concrete at tiling time (same contract as chunk_gated_delta_rule).
      return ge::GRAPH_FAILED;
    }
    rows *= d;
  }
  if (rows <= 0 || rows > INT64_MAX / h) {
    return ge::GRAPH_FAILED;
  }
  // The [rows] rstd contract is written by the infershape; a negative dim means the graph was
  // compiled before shapes resolved (state-graph deployment) and stays acceptable.
  if (rstdShape.GetDim(0) >= 0 && rstdShape.GetDim(0) != rows) {
    return ge::GRAPH_FAILED;
  }

  const ge::DataType fp16 = ge::DT_FLOAT16;
  auto x1Desc = context_->GetInputDesc(X1_IDX);
  auto x2Desc = context_->GetInputDesc(X2_IDX);
  auto gammaDesc = context_->GetInputDesc(GAMMA_IDX);
  auto yDesc = context_->GetOutputDesc(Y_IDX);
  auto sumDesc = context_->GetOutputDesc(SUM_IDX);
  auto rstdDesc = context_->GetOutputDesc(RSTD_IDX);
  if (x1Desc == nullptr || x2Desc == nullptr || gammaDesc == nullptr || yDesc == nullptr || sumDesc == nullptr ||
      rstdDesc == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (x1Desc->GetDataType() != fp16 || x2Desc->GetDataType() != fp16 || gammaDesc->GetDataType() != fp16 ||
      yDesc->GetDataType() != fp16 || sumDesc->GetDataType() != fp16 || rstdDesc->GetDataType() != ge::DT_FLOAT) {
    return ge::GRAPH_FAILED;
  }

  float epsilon = EPSILON_DEFAULT;
  int64_t addResidual = 0;
  const auto attrs = context_->GetAttrs();
  if (attrs != nullptr) {
    const auto epsilonPtr = attrs->GetAttrPointer<float>(EPSILON_ATTR_IDX);
    if (epsilonPtr != nullptr) {
      epsilon = *epsilonPtr;
    }
    const auto addResidualPtr = attrs->GetAttrPointer<int64_t>(ADD_RESIDUAL_ATTR_IDX);
    if (addResidualPtr != nullptr) {
      addResidual = *addResidualPtr;
    }
  }
  if (addResidual != 0 && addResidual != 1) {
    return ge::GRAPH_FAILED;
  }

  tilingData_.rows = rows;
  tilingData_.h = h;
  tilingData_.reps1 = (h + REDUCE_REPEAT - 1) / REDUCE_REPEAT;
  tilingData_.pad = tilingData_.reps1 * REDUCE_REPEAT - h;
  tilingData_.invH = 1.0F / static_cast<float>(h);
  tilingData_.epsilon = epsilon;
  tilingData_.addResidual = static_cast<uint32_t>(addResidual);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerGemmaRmsNormTiling::PostTiling(uint64_t aivNum) {
  const int64_t blockDim =
    (tilingData_.rows < static_cast<int64_t>(aivNum)) ? tilingData_.rows : static_cast<int64_t>(aivNum);
  context_->SetBlockDim(static_cast<uint32_t>(blockDim));
  context_->SetTilingKey(0);  // fp16-only kernel: single key (add mode is a runtime branch)

  auto td = context_->GetTilingData<tiling_detail::InnerGemmaRmsNormTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  *td = tilingData_;  // struct copy into the raw tiling buffer

  size_t *workspaces = context_->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaces[0] = 0;  // pure-AIV elementwise-class kernel: no workspace
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerGemmaRmsNormTiling::DoTiling() {
  // ParseAndCheck dereferences every shape/desc accessor unconditionally, so all of them are
  // validated here up front (the accessors are nullable by contract even for REQUIRED params).
  if (context_ == nullptr || context_->GetInputShape(X1_IDX) == nullptr || context_->GetInputShape(X2_IDX) == nullptr ||
      context_->GetInputShape(GAMMA_IDX) == nullptr || context_->GetOutputShape(Y_IDX) == nullptr ||
      context_->GetOutputShape(SUM_IDX) == nullptr || context_->GetOutputShape(RSTD_IDX) == nullptr ||
      context_->GetInputDesc(X1_IDX) == nullptr || context_->GetInputDesc(X2_IDX) == nullptr ||
      context_->GetInputDesc(GAMMA_IDX) == nullptr || context_->GetOutputDesc(Y_IDX) == nullptr ||
      context_->GetOutputDesc(SUM_IDX) == nullptr || context_->GetOutputDesc(RSTD_IDX) == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (ParseAndCheck() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  auto platformInfoPtr = context_->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  const uint64_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aivNum == 0) {
    return ge::GRAPH_FAILED;
  }

  return PostTiling(aivNum);
}

// Tiling dispatch entry: construct a standalone tiling object and run DoTiling.
static ge::graphStatus InnerGemmaRmsNormTilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  InnerGemmaRmsNormTiling t(context);
  return t.DoTiling();
}

// Registration: the second parameter is the tiling-data size, by which the framework reserves
// the buffer for GetTilingData<>.
IMPL_OP_OPTILING(InnerGemmaRmsNorm)
  .Tiling(InnerGemmaRmsNormTilingFunc, sizeof(tiling_detail::InnerGemmaRmsNormTilingData));

}  // namespace optiling
