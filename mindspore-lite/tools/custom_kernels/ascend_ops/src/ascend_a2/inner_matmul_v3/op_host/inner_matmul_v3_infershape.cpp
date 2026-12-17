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
 * \file inner_matmul_v3_infershape.cpp
 * \brief InferShape/InferDataType for InnerMatmulV3.
 *
 *   y = [*x1.leading, x2.dim0]   x1 is [..., M, K], x2 is [N, K]
 *   y dtype = x1 dtype
 *
 * This is what CANN's built-in MatMulV3 is missing in graph mode, and the reason the op exists
 * as a custom operator at all: without a registered dtype/shape inference a graph node of type
 * MatMulV3 never gets past the converter, whatever its kernels can do.
 *
 * The activation's leading dims are carried over verbatim and only its feature dim is replaced,
 * which is exactly F.linear's rule for an N-D input -- the decode graph hands over a
 * [B, S, H] tensor, so an N-D activation is the normal case. Copying the dims rather than
 * recomputing them keeps a dynamic (-1) dim dynamic all the way to the runtime tiling pass.
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

namespace ops {

// Input/output indices (kept consistent with the operator prototype definition).
constexpr size_t X1_INPUT_INDEX = 0;
constexpr size_t X2_INPUT_INDEX = 1;
constexpr size_t Y_OUTPUT_INDEX = 0;

// y keeps x1's rank, so x1 has to have at least the feature dim.
constexpr size_t MIN_ACTIVATION_RANK = 2;

static ge::graphStatus InferShapeInnerMatmulV3(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const gert::Shape *x1Shape = context->GetInputShape(X1_INPUT_INDEX);
  const gert::Shape *x2Shape = context->GetInputShape(X2_INPUT_INDEX);
  gert::Shape *yShape = context->GetOutputShape(Y_OUTPUT_INDEX);
  if (x1Shape == nullptr || x2Shape == nullptr || yShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const size_t x1Rank = x1Shape->GetDimNum();
  if (x1Rank < MIN_ACTIVATION_RANK || x2Shape->GetDimNum() < MIN_ACTIVATION_RANK) {
    return ge::GRAPH_FAILED;
  }

  yShape->SetDimNum(x1Rank);
  for (size_t i = 0; i + 1 < x1Rank; ++i) {
    yShape->SetDim(i, x1Shape->GetDim(i));
  }
  yShape->SetDim(x1Rank - 1, x2Shape->GetDim(0));
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeInnerMatmulV3(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(Y_OUTPUT_INDEX, context->GetInputDataType(X1_INPUT_INDEX));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InnerMatmulV3).InferShape(InferShapeInnerMatmulV3).InferDataType(InferDataTypeInnerMatmulV3);
}  // namespace ops
