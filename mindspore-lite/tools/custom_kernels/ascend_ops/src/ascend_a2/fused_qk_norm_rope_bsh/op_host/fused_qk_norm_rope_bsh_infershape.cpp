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
 * \file fused_qk_norm_rope_bsh_infershape.cpp
 * \brief InferShape/InferDataType for FusedQKNormRopeBSH.
 *
 *   q_out shape = q   dtype = q dtype (FLOAT16)
 *   k_out shape = k   dtype = k dtype (FLOAT16)
 *
 * Both outputs keep the exact input layout: the op never transposes, so the graph needs no
 * TransData on either side. Dynamic dims propagate as -1 (the shapes are mirrored, not
 * derived), so infershape is valid before the leading dims resolve.
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

const size_t Q_INDEX = 0;
const size_t K_INDEX = 1;
const size_t Q_OUT_INDEX = 0;
const size_t K_OUT_INDEX = 1;

static ge::graphStatus InferShapeFusedQKNormRopeBSH(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeQ = context->GetInputShape(Q_INDEX);
  auto shapeK = context->GetInputShape(K_INDEX);
  auto shapeQOut = context->GetOutputShape(Q_OUT_INDEX);
  auto shapeKOut = context->GetOutputShape(K_OUT_INDEX);
  if (shapeQ == nullptr || shapeK == nullptr || shapeQOut == nullptr || shapeKOut == nullptr) {
    return ge::GRAPH_FAILED;
  }
  *shapeQOut = *shapeQ;
  *shapeKOut = *shapeK;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedQKNormRopeBSH(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(Q_OUT_INDEX, context->GetInputDataType(Q_INDEX));
  context->SetOutputDataType(K_OUT_INDEX, context->GetInputDataType(K_INDEX));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedQKNormRopeBSH)
  .InferShape(InferShapeFusedQKNormRopeBSH)
  .InferDataType(InferDataTypeFusedQKNormRopeBSH);
}  // namespace ops
