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

/* inner_moe_decode_up_infershape.cpp InferShape/InferDataType for InnerMoeDecodeUp. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

namespace {
constexpr int64_t W_DIM_NUM = 3;       // w is [E, 2*I, H]
constexpr int64_t OUT_DIM_NUM = 2;     // out is [TOPK, I]
constexpr int64_t GATE_UP_FACTOR = 2;  // the 2*I weight rows split into gate and up
}  // namespace

static ge::graphStatus InferShapeInnerMoeDecodeUp(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeW = context->GetInputShape(1);    // [E, 2*I, H]
  auto shapeIdx = context->GetInputShape(2);  // [TOPK] (a [1, TOPK] layout is also accepted)
  auto shapeOut = context->GetOutputShape(0);
  if (shapeW == nullptr || shapeIdx == nullptr || shapeOut == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (shapeW->GetDimNum() != W_DIM_NUM) {
    return ge::GRAPH_FAILED;
  }
  const int64_t topk = shapeIdx->GetShapeSize();
  const int64_t twoI = shapeW->GetDim(1);
  if (topk <= 0 || twoI <= 0 || twoI % GATE_UP_FACTOR != 0) {
    return ge::GRAPH_FAILED;
  }
  shapeOut->SetDimNum(OUT_DIM_NUM);
  shapeOut->SetDim(0, topk);
  shapeOut->SetDim(1, twoI / GATE_UP_FACTOR);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeInnerMoeDecodeUp(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType xDtype = context->GetInputDataType(0);
  if (xDtype == ge::DT_UNDEFINED) {
    return ge::GRAPH_FAILED;
  }
  if (context->SetOutputDataType(0, xDtype) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InnerMoeDecodeUp)
  .InferShape(InferShapeInnerMoeDecodeUp)
  .InferDataType(InferDataTypeInnerMoeDecodeUp);

}  // namespace ops
