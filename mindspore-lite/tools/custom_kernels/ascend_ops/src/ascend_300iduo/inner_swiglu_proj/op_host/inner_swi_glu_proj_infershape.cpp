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
// InnerSwiGLUProj infershape: x1 [M,K] @ x2 [K,2N] -> y [M,N].
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

namespace {
constexpr size_t kRank = 2;
constexpr int64_t kEvenFactor = 2;

static uint32_t InnerSwiGLUProjInferShape(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto x1Shape = context->GetInputShape(0);
  auto x2Shape = context->GetInputShape(1);
  auto outShape = context->GetOutputShape(0);
  if (x1Shape == nullptr || x2Shape == nullptr || outShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (x1Shape->GetDimNum() != kRank || x2Shape->GetDimNum() != kRank) {
    return ge::GRAPH_FAILED;
  }
  const int64_t m = x1Shape->GetDim(0);
  const int64_t k1 = x1Shape->GetDim(1);
  const int64_t k2 = x2Shape->GetDim(0);
  const int64_t n2 = x2Shape->GetDim(1);
  if (m <= 0 || k1 <= 0 || k2 <= 0 || n2 <= 0 || k1 != k2 || (n2 % kEvenFactor) != 0) {
    return ge::GRAPH_FAILED;
  }
  outShape->SetDimNum(kRank);
  outShape->SetDim(0, m);
  outShape->SetDim(1, n2 / kEvenFactor);
  return ge::GRAPH_SUCCESS;
}

static uint32_t InnerSwiGLUProjInferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

// The registration macro must stay at global scope; static keeps the registration object
// translation-unit local while its constructor still runs at load time.
static IMPL_OP_INFERSHAPE(InnerSwiGLUProj)
  .InferShape(InnerSwiGLUProjInferShape)
  .InferDataType(InnerSwiGLUProjInferDataType);
