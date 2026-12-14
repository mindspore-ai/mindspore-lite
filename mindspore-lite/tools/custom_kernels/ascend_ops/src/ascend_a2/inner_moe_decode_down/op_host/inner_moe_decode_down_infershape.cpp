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

/* inner_moe_decode_down_infershape.cpp InferShape/InferDataType for InnerMoeDecodeDown. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

namespace {
constexpr int64_t W_DIM_NUM = 3;  // w: [E, H, I]
constexpr int64_t W_H_DIM_IDX = 1;
}  // namespace

static ge::graphStatus InferShapeInnerMoeDecodeDown(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeW = context->GetInputShape(1);  // [E, H, I]
  auto shapeOut = context->GetOutputShape(0);
  if (shapeW == nullptr || shapeOut == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (shapeW->GetDimNum() != W_DIM_NUM) {
    return ge::GRAPH_FAILED;
  }
  const int64_t H = shapeW->GetDim(W_H_DIM_IDX);
  if (H <= 0) {
    return ge::GRAPH_FAILED;
  }
  shapeOut->SetDimNum(1);
  shapeOut->SetDim(0, H);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeInnerMoeDecodeDown(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InnerMoeDecodeDown)
  .InferShape(InferShapeInnerMoeDecodeDown)
  .InferDataType(InferDataTypeInnerMoeDecodeDown);

}  // namespace ops
