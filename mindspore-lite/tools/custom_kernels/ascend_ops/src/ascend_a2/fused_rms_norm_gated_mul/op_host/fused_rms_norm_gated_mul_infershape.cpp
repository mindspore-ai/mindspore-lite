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

/* fused_rms_norm_gated_mul_infershape.cpp InferShape/InferDataType for FusedRmsNormGatedMul. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeFusedRmsNormGatedMul(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeX = context->GetInputShape(0);
  auto shapeW = context->GetInputShape(1);
  auto shapeG = context->GetInputShape(2);
  auto shapeY = context->GetOutputShape(0);
  if (shapeX == nullptr || shapeW == nullptr || shapeG == nullptr || shapeY == nullptr) {
    return ge::GRAPH_FAILED;
  }
  // y has exactly x's shape (gate must match it; tiling re-checks).
  const size_t rank = shapeX->GetDimNum();
  shapeY->SetDimNum(rank);
  for (size_t i = 0; i < rank; ++i) {
    shapeY->SetDim(i, shapeX->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedRmsNormGatedMul(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedRmsNormGatedMul)
  .InferShape(InferShapeFusedRmsNormGatedMul)
  .InferDataType(InferDataTypeFusedRmsNormGatedMul);

}  // namespace ops
