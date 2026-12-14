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

/* inner_hyperconn_group_norm_infershape.cpp InferShape/InferDataType for InnerHyperconnGroupNorm. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

namespace {
constexpr size_t IDX_IN_HYPER_INPUT = 0;
constexpr size_t IDX_OUT_NORMED = 0;
constexpr size_t ATTR_IDX_GROUP_SIZE = 0;
}  // namespace

static ge::graphStatus InferShapeInnerHyperconnGroupNorm(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t *gsPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_GROUP_SIZE);
  if (gsPtr == nullptr || *gsPtr < 1) {
    return ge::GRAPH_FAILED;
  }

  auto shapeX = context->GetInputShape(IDX_IN_HYPER_INPUT);
  auto shapeOut = context->GetOutputShape(IDX_OUT_NORMED);
  if (shapeX == nullptr || shapeOut == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t dimNum = shapeX->GetDimNum();
  if (dimNum < 1) {
    return ge::GRAPH_FAILED;
  }
  // Concrete last dim must split evenly into group_size streams; dynamic (-1)
  // dims pass through (validated again at tiling time on concrete shapes).
  const int64_t cols = shapeX->GetDim(dimNum - 1);
  if (cols > 0 && cols % *gsPtr != 0) {
    return ge::GRAPH_FAILED;
  }

  *shapeOut = *shapeX;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeInnerHyperconnGroupNorm(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(IDX_OUT_NORMED, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InnerHyperconnGroupNorm)
  .InferShape(InferShapeInnerHyperconnGroupNorm)
  .InferDataType(InferDataTypeInnerHyperconnGroupNorm);

}  // namespace ops
