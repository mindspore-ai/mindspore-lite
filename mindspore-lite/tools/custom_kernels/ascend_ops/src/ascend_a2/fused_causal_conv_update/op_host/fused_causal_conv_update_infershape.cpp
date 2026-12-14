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

/* fused_causal_conv_update_infershape.cpp InferShape/InferDataType for
 * FusedCausalConvUpdate. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

namespace {
constexpr int64_t INPUT_X_DIM_NUM = 3;      // x: [B, C, T]
constexpr int64_t INPUT_STATE_DIM_NUM = 3;  // state: [B, C, K]
constexpr size_t STATE_INPUT_INDEX = 3;
constexpr size_t STATE_OUTPUT_INDEX = 1;
}  // namespace

static ge::graphStatus InferShapeFusedCausalConvUpdate(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeX = context->GetInputShape(0);  // [B, C, T]
  auto shapeState = context->GetInputShape(STATE_INPUT_INDEX);
  auto shapeY = context->GetOutputShape(0);
  auto shapeSO = context->GetOutputShape(STATE_OUTPUT_INDEX);
  if (shapeX == nullptr || shapeState == nullptr || shapeY == nullptr || shapeSO == nullptr) {
    return ge::GRAPH_FAILED;
  }
  // y mirrors x and state_out mirrors state; the tiling contract is 3-D only,
  // so reject other ranks instead of copying them into the outputs.
  if (shapeX->GetDimNum() != INPUT_X_DIM_NUM || shapeState->GetDimNum() != INPUT_STATE_DIM_NUM) {
    return ge::GRAPH_FAILED;
  }
  shapeY->SetDimNum(INPUT_X_DIM_NUM);
  for (int64_t i = 0; i < INPUT_X_DIM_NUM; i++) {
    shapeY->SetDim(i, shapeX->GetDim(i));
  }
  shapeSO->SetDimNum(INPUT_STATE_DIM_NUM);
  for (int64_t i = 0; i < INPUT_STATE_DIM_NUM; i++) {
    shapeSO->SetDim(i, shapeState->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedCausalConvUpdate(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, context->GetInputDataType(0));
  // state_out shares the state input's layout and dtype.
  context->SetOutputDataType(STATE_OUTPUT_INDEX, context->GetInputDataType(STATE_INPUT_INDEX));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedCausalConvUpdate)
  .InferShape(InferShapeFusedCausalConvUpdate)
  .InferDataType(InferDataTypeFusedCausalConvUpdate);

}  // namespace ops
