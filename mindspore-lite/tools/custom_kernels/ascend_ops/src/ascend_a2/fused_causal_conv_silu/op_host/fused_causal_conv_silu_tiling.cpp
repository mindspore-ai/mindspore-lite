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

/* fused_causal_conv_silu_tiling.cpp Host tiling implementation for FusedCausalConvSilu. */

#include "fused_causal_conv_silu_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr int64_t K_TAPS = 4;
constexpr int64_t VAL_ELEMS = 8;
constexpr int64_t ALIGN16 = 16;
constexpr int64_t INPUT_X_DIM_NUM = 3;      // x: [B, T, S]
constexpr int64_t INPUT_W_DIM_NUM = 2;      // w: [K, C]
constexpr int64_t INPUT_CACHE_DIM_NUM = 3;  // conv_state_in: [B, K, C]
constexpr size_t CACHE_IDX_B = 0;           // conv_state_in axes
constexpr size_t CACHE_IDX_K = 1;
constexpr size_t CACHE_IDX_C = 2;
constexpr size_t INPUT_DESC_NUM = 5;     // x, weight, bias, seq_len, conv_state_in
constexpr size_t INPUT_IDX_SEQ_LEN = 3;  // seq_len is the 4th input
constexpr size_t INPUT_IDX_CACHE = 4;    // conv_state_in is the 5th input
constexpr size_t OUTPUT_DESC_NUM = 2;    // y, conv_state

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  auto shapeX = context->GetInputShape(0);
  auto shapeW = context->GetInputShape(1);
  auto shapeB = context->GetInputShape(2);
  auto shapeVal = context->GetInputShape(3);
  auto shapeC = context->GetInputShape(INPUT_IDX_CACHE);
  if (shapeX == nullptr || shapeW == nullptr || shapeB == nullptr || shapeVal == nullptr || shapeC == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &xO = shapeX->GetOriginShape();
  const auto &wO = shapeW->GetOriginShape();
  const auto &bO = shapeB->GetOriginShape();
  const auto &valO = shapeVal->GetOriginShape();
  const auto &cO = shapeC->GetOriginShape();

  if (xO.GetDimNum() != INPUT_X_DIM_NUM || wO.GetDimNum() != INPUT_W_DIM_NUM || bO.GetDimNum() != 1 ||
      valO.GetDimNum() != 1 || cO.GetDimNum() != INPUT_CACHE_DIM_NUM) {
    return ge::GRAPH_FAILED;
  }
  const int64_t B = xO.GetDim(0);
  const int64_t T = xO.GetDim(1);
  const int64_t S = xO.GetDim(2);
  const int64_t K = wO.GetDim(0);
  const int64_t C = wO.GetDim(1);
  if (B != 1 || T < 1) {
    return ge::GRAPH_FAILED;
  }
  if (K != K_TAPS) {
    return ge::GRAPH_FAILED;
  }
  if (C < ALIGN16 || C % ALIGN16 != 0 || C % fused_causal_conv_silu_tiling_detail::kFusedConvTileC != 0) {
    return ge::GRAPH_FAILED;
  }
  if (S < C || S % ALIGN16 != 0) {
    return ge::GRAPH_FAILED;
  }
  if (bO.GetDim(0) != C || valO.GetDim(0) != VAL_ELEMS) {
    return ge::GRAPH_FAILED;
  }
  // The cache supplies the window's left context: its rows 1..K-1 must line up with the
  // window geometry (B, K, C) exactly. Fresh sequences pass a zeros constant of this shape.
  if (cO.GetDim(CACHE_IDX_B) != B || cO.GetDim(CACHE_IDX_K) != K || cO.GetDim(CACHE_IDX_C) != C) {
    return ge::GRAPH_FAILED;
  }

  // x/weight/bias/conv_state_in/y/conv_state must all share ONE flexible dtype (BF16 or FP16):
  // the kernel dispatch keys on x's dtype alone, so mixed combinations are rejected here. The
  // fp32 math is shared by both instantiations.
  for (size_t i = 0; i < INPUT_DESC_NUM; i++) {
    auto desc = context->GetInputDesc(i);
    if (desc == nullptr) {
      return ge::GRAPH_FAILED;
    }
    if (i == INPUT_IDX_SEQ_LEN) {
      if (desc->GetDataType() != ge::DT_INT32) {
        return ge::GRAPH_FAILED;
      }
      continue;
    }
    if (desc->GetDataType() != ge::DT_BF16 && desc->GetDataType() != ge::DT_FLOAT16) {
      return ge::GRAPH_FAILED;
    }
  }
  for (size_t i = 0; i < OUTPUT_DESC_NUM; i++) {
    auto desc = context->GetOutputDesc(i);
    if (desc == nullptr || (desc->GetDataType() != ge::DT_BF16 && desc->GetDataType() != ge::DT_FLOAT16)) {
      return ge::GRAPH_FAILED;
    }
  }
  const auto dtypeX = context->GetInputDesc(0)->GetDataType();
  for (size_t i = 1; i < INPUT_DESC_NUM; i++) {
    if (i == INPUT_IDX_SEQ_LEN) {
      continue;
    }
    if (context->GetInputDesc(i)->GetDataType() != dtypeX) {
      return ge::GRAPH_FAILED;
    }
  }
  for (size_t i = 0; i < OUTPUT_DESC_NUM; i++) {
    if (context->GetOutputDesc(i)->GetDataType() != dtypeX) {
      return ge::GRAPH_FAILED;
    }
  }

  // x/weight/bias/conv_state_in/y/conv_state share ONE flexible dtype (checked above); the
  // kernel dispatch keys on x's dtype alone. Fresh sequences pass a zeros conv_state_in.
  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  uint64_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aivNum == 0) {
    return ge::GRAPH_FAILED;
  }
  int64_t usedCoreNum = static_cast<int64_t>(aivNum);

  auto td = context->GetTilingData<fused_causal_conv_silu_tiling_detail::FusedCausalConvSiluTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  td->T = T;
  td->C = C;
  td->S = S;
  td->K = K;
  td->usedCoreNum = usedCoreNum;
  td->isFp16 = (dtypeX == ge::DT_FLOAT16) ? 1 : 0;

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

ge::graphStatus FusedCausalConvSiluTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(FusedCausalConvSilu)
  .Tiling(FusedCausalConvSiluTilingFunc, sizeof(fused_causal_conv_silu_tiling_detail::FusedCausalConvSiluTilingData));

}  // namespace optiling
