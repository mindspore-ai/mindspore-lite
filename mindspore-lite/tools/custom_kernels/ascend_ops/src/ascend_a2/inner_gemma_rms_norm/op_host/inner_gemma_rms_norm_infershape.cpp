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
 * \file inner_gemma_rms_norm_infershape.cpp
 * \brief InferShape/InferDataType for InnerGemmaRmsNorm.
 *
 *   y, sum shape = x1      dtype = x1 dtype (FLOAT16)
 *   rstd   shape = [rows]  dtype = FLOAT32, rows = prod of x1 dims except the last
 *          (dynamic leading dims propagate as -1)
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

const size_t X1_INDEX = 0;
const size_t Y_INDEX = 0;
const size_t SUM_INDEX = 1;
const size_t RSTD_INDEX = 2;

static ge::graphStatus InferShapeInnerGemmaRmsNorm(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeX1 = context->GetInputShape(X1_INDEX);
  auto shapeY = context->GetOutputShape(Y_INDEX);
  auto shapeSum = context->GetOutputShape(SUM_INDEX);
  auto shapeRstd = context->GetOutputShape(RSTD_INDEX);
  if (shapeX1 == nullptr || shapeY == nullptr || shapeSum == nullptr || shapeRstd == nullptr ||
      shapeX1->GetDimNum() < 1) {
    return ge::GRAPH_FAILED;
  }

  // y follows x1, and so does the carried residual (dangling in pure mode, still typed)
  *shapeY = *shapeX1;
  *shapeSum = *shapeX1;

  // rstd = [prod(dims except last)]; a dynamic leading dim keeps the product unknown
  int64_t rows = 1;
  bool dynamic = false;
  for (size_t i = 0; i + 1 < shapeX1->GetDimNum(); ++i) {
    const int64_t d = shapeX1->GetDim(i);
    if (d < 0) {
      dynamic = true;
      break;
    }
    // Same overflow guard as the tiling: an overflowing product would install a bogus
    // negative concrete dim instead of staying dynamic, while tiling would reject the graph.
    if (d != 0 && rows > INT64_MAX / d) {
      return ge::GRAPH_FAILED;
    }
    rows *= d;
  }
  shapeRstd->SetDimNum(1);
  shapeRstd->SetDim(0, dynamic ? -1 : rows);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeInnerGemmaRmsNorm(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(Y_INDEX, context->GetInputDataType(X1_INDEX));
  context->SetOutputDataType(SUM_INDEX, context->GetInputDataType(X1_INDEX));
  context->SetOutputDataType(RSTD_INDEX, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InnerGemmaRmsNorm)
  .InferShape(InferShapeInnerGemmaRmsNorm)
  .InferDataType(InferDataTypeInnerGemmaRmsNorm);
}  // namespace ops
