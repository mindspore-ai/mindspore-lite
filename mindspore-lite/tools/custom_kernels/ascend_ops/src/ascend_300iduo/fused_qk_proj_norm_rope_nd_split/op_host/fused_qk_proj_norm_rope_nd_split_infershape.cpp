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

#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
constexpr uint32_t kXInput = 0;
constexpr uint32_t kWqInput = 1;
constexpr uint32_t kQImgOutput = 0;
constexpr uint32_t kQTxtOutput = 1;
constexpr uint32_t kKOutput = 2;
constexpr uint32_t kKTxtOutput = 3;
constexpr size_t kAttrTextLen = 3;
constexpr size_t kXRank = 3;
constexpr size_t kWRank = 2;

// q_img [B, S-text_len, N], q_txt [B, text_len, N], k [B, S, N],
// k_txt [B, text_len, N]; dtype fp16. The shape contract is enforced by tiling.
uint32_t FusedQkProjNormRopeNdSplitInferShape(InferShapeContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  auto wqShape = context->GetInputShape(kWqInput);
  if (xShape == nullptr || wqShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (xShape->GetDimNum() != kXRank || wqShape->GetDimNum() != kWRank) {
    return ge::GRAPH_FAILED;
  }
  auto attrs = context->GetAttrs();
  const int64_t *textLenPtr = (attrs != nullptr) ? attrs->GetAttrPointer<int64_t>(kAttrTextLen) : nullptr;
  if (textLenPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t textLen = *textLenPtr;
  const int64_t b = xShape->GetDim(0);
  const int64_t s = xShape->GetDim(1);
  const int64_t n = wqShape->GetDim(1);
  if (textLen <= 0 || (s >= 0 && textLen >= s)) {
    return ge::GRAPH_FAILED;
  }
  auto qImgShape = context->GetOutputShape(kQImgOutput);
  auto qTxtShape = context->GetOutputShape(kQTxtOutput);
  auto kShape = context->GetOutputShape(kKOutput);
  auto kTxtShape = context->GetOutputShape(kKTxtOutput);
  if (qImgShape == nullptr || qTxtShape == nullptr || kShape == nullptr || kTxtShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto setShape = [b, n](gert::Shape *shape, int64_t seq) -> bool {
    shape->SetDimNum(kXRank);
    shape->SetDim(0, b);
    shape->SetDim(1, seq);
    shape->SetDim(2, n);
    return true;
  };
  setShape(qImgShape, (s >= 0) ? (s - textLen) : -1);
  setShape(qTxtShape, textLen);
  setShape(kShape, s);
  setShape(kTxtShape, textLen);
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedQkProjNormRopeNdSplitInferDataType(InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(kQImgOutput, ge::DT_FLOAT16);
  context->SetOutputDataType(kQTxtOutput, ge::DT_FLOAT16);
  context->SetOutputDataType(kKOutput, ge::DT_FLOAT16);
  context->SetOutputDataType(kKTxtOutput, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace {
IMPL_OP_INFERSHAPE(FusedQkProjNormRopeNdSplit)
  .InferShape(FusedQkProjNormRopeNdSplitInferShape)
  .InferDataType(FusedQkProjNormRopeNdSplitInferDataType);
}  // namespace
