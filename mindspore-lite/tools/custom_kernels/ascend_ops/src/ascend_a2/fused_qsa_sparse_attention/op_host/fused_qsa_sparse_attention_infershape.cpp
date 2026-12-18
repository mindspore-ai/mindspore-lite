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
 * \file fused_qsa_sparse_attention_infershape.cpp
 * \brief out shape = query shape [B, Tq, Hq, 256], dtype BF16.
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

// query/out are [B, Tq, Hq, D]; the op rejects every other rank here.
constexpr size_t kQueryRank = 4;

static ge::graphStatus InferShapeFusedQsaSparseAttention(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeQuery = context->GetInputShape(0);
  auto shapeOut = context->GetOutputShape(0);
  if (shapeQuery == nullptr || shapeOut == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (shapeQuery->GetDimNum() != kQueryRank) {
    return ge::GRAPH_FAILED;
  }
  // fully static 4-D contract: never propagate an UNKNOWN_DIM (-1/-2) to out
  for (size_t i = 0; i < shapeQuery->GetDimNum(); i++) {
    if (shapeQuery->GetDim(i) < 0) {
      return ge::GRAPH_FAILED;
    }
  }
  *shapeOut = *shapeQuery;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedQsaSparseAttention(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedQsaSparseAttention)
  .InferShape(InferShapeFusedQsaSparseAttention)
  .InferDataType(InferDataTypeFusedQsaSparseAttention);
}  // namespace ops
