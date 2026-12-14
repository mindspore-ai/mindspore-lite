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

/* fused_causal_conv_update_tiling.cpp Host tiling implementation for
 * FusedCausalConvUpdate. */

#include "fused_causal_conv_update_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr int64_t K_TAPS = fused_causal_conv_update_tiling_detail::FUSED_CAUSAL_CONV_UPDATE_NUM_TAPS;
constexpr int64_t TILE_C = fused_causal_conv_update_tiling_detail::FUSED_CAUSAL_CONV_UPDATE_TILE_C;
constexpr int64_t MAX_T = fused_causal_conv_update_tiling_detail::FUSED_CAUSAL_CONV_UPDATE_MAX_T;
constexpr int64_t INPUT_X_DIM_NUM = 3;      // x: [B, C, T]
constexpr int64_t INPUT_W_DIM_NUM = 2;      // w: [C, K]
constexpr int64_t INPUT_STATE_DIM_NUM = 3;  // state: [B, C, K]
constexpr int64_t DIM_2 = 2;                // third axis of x (T) and state (K)
constexpr size_t INPUT_DESC_NUM = 4;        // x, weight, bias, state
constexpr size_t OUTPUT_DESC_NUM = 2;       // y, state_out
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t OUTPUT_STATE_INDEX = 1;

/* The shapes this kernel is built for: [B, C, T] x, [C, K] kernel, [C] bias
 * and a [B, C, K] state, with C a multiple of the per-core tile. */
struct ConvShape {
  int64_t batch{0};
  int64_t channels{0};
  int64_t tokens{0};
  int64_t taps{0};
};

bool CheckDims(const ConvShape &shape, int64_t kernel_rows, int64_t bias_len) {
  if (shape.batch < 1 || shape.tokens < 1 || shape.tokens > MAX_T) {
    return false;
  }
  if (shape.taps != K_TAPS || kernel_rows != shape.channels || bias_len != shape.channels) {
    return false;
  }
  return shape.channels > 0 && shape.channels % TILE_C == 0;
}

bool SameShape(const gert::Shape &lhs, const gert::Shape &rhs) {
  if (lhs.GetDimNum() != rhs.GetDimNum()) {
    return false;
  }
  for (int64_t i = 0; i < lhs.GetDimNum(); i++) {
    if (lhs.GetDim(i) != rhs.GetDim(i)) {
      return false;
    }
  }
  return true;
}

bool GetShapes(const gert::TilingContext &context, ConvShape &shape) {
  auto shapeX = context.GetInputShape(0);
  auto shapeW = context.GetInputShape(1);
  auto shapeB = context.GetInputShape(2);
  auto shapeSt = context.GetInputShape(3);
  auto shapeY = context.GetOutputShape(OUTPUT_Y_INDEX);
  auto shapeSO = context.GetOutputShape(OUTPUT_STATE_INDEX);
  if (shapeX == nullptr || shapeW == nullptr || shapeB == nullptr || shapeSt == nullptr || shapeY == nullptr ||
      shapeSO == nullptr) {
    return false;
  }
  const auto &xO = shapeX->GetOriginShape();
  const auto &wO = shapeW->GetOriginShape();
  const auto &bO = shapeB->GetOriginShape();
  const auto &stO = shapeSt->GetOriginShape();
  const auto &yO = shapeY->GetOriginShape();
  const auto &soO = shapeSO->GetOriginShape();
  if (xO.GetDimNum() != INPUT_X_DIM_NUM || wO.GetDimNum() != INPUT_W_DIM_NUM || bO.GetDimNum() != 1 ||
      stO.GetDimNum() != INPUT_STATE_DIM_NUM) {
    return false;
  }
  shape.batch = xO.GetDim(0);
  shape.channels = xO.GetDim(1);
  shape.tokens = xO.GetDim(DIM_2);
  shape.taps = wO.GetDim(1);
  if (stO.GetDim(0) != shape.batch || stO.GetDim(1) != shape.channels || stO.GetDim(DIM_2) != shape.taps) {
    return false;
  }
  // The kernel writes y with x's extents and state_out with state's extents;
  // reject mismatched outputs instead of overrunning their device buffers.
  if (!SameShape(yO, xO) || !SameShape(soO, stO)) {
    return false;
  }
  return CheckDims(shape, wO.GetDim(0), bO.GetDim(0));
}

bool AllBf16(const gert::TilingContext &context) {
  for (size_t i = 0; i < INPUT_DESC_NUM; i++) {
    auto desc = context.GetInputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_BF16) {
      return false;
    }
  }
  for (size_t i = 0; i < OUTPUT_DESC_NUM; i++) {
    auto desc = context.GetOutputDesc(i);
    if (desc == nullptr || desc->GetDataType() != ge::DT_BF16) {
      return false;
    }
  }
  return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  ConvShape shape;
  auto td = context->GetTilingData<fused_causal_conv_update_tiling_detail::FusedCausalConvUpdateTilingData>();
  auto platformInfoPtr = context->GetPlatformInfo();
  if (td == nullptr || platformInfoPtr == nullptr || !GetShapes(*context, shape) || !AllBf16(*context)) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  uint64_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aivNum == 0) {
    return ge::GRAPH_FAILED;
  }
  const int64_t units = shape.batch * (shape.channels / TILE_C);
  const int64_t usedCoreNum = units < static_cast<int64_t>(aivNum) ? units : static_cast<int64_t>(aivNum);

  td->B = shape.batch;
  td->C = shape.channels;
  td->T = shape.tokens;
  td->K = shape.taps;
  td->usedCoreNum = usedCoreNum;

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

ge::graphStatus FusedCausalConvUpdateTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(FusedCausalConvUpdate)
  .Tiling(FusedCausalConvUpdateTilingFunc,
          sizeof(fused_causal_conv_update_tiling_detail::FusedCausalConvUpdateTilingData));

}  // namespace optiling
