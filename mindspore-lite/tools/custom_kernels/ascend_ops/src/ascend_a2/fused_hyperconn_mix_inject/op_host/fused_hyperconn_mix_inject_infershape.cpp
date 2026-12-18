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

/* fused_hyperconn_mix_inject_infershape.cpp InferShape/InferDataType for FusedHyperconnMixInject. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/fused_hyperconn_mix_inject_tiling_data.h"

namespace ops {

namespace {
constexpr size_t IDX_IN_NORMED = 0;
constexpr size_t IDX_IN_INJECT_LOGITS = 2;
constexpr size_t IDX_IN_BLOCK_OUT = 3;
constexpr size_t IDX_IN_HYPER_INPUT = 4;
constexpr size_t IDX_OUT_MIXED = 0;
constexpr size_t IDX_OUT_NEW_HIDDEN = 1;
constexpr size_t ATTR_IDX_WITH_INJECT = 0;
}  // namespace

static ge::graphStatus InferShapeFusedHyperconnMixInject(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const bool *withInjectPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_WITH_INJECT);
  const bool withInject = withInjectPtr == nullptr ? true : *withInjectPtr;

  auto shapeNormed = context->GetInputShape(IDX_IN_NORMED);
  auto shapeLogits = context->GetInputShape(IDX_IN_INJECT_LOGITS);
  auto shapeMixed = context->GetOutputShape(IDX_OUT_MIXED);
  auto shapeNewHidden = context->GetOutputShape(IDX_OUT_NEW_HIDDEN);
  if (shapeNormed == nullptr || shapeLogits == nullptr || shapeMixed == nullptr || shapeNewHidden == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t dimNum = shapeNormed->GetDimNum();
  if (dimNum < 1 || shapeLogits->GetDimNum() < 1) {
    return ge::GRAPH_FAILED;
  }
  const int64_t cols = shapeNormed->GetDim(dimNum - 1);
  const int64_t ns = shapeLogits->GetDim(shapeLogits->GetDimNum() - 1);
  // Concrete dims must be consistent; dynamic (-1) dims pass through (validated
  // again at tiling time on concrete shapes).
  if (cols > 0 && ns > 0 && (cols % ns != 0 || ns > fused_hyperconn_mix_inject_tiling_detail::HMI_MAX_STREAMS)) {
    return ge::GRAPH_FAILED;
  }
  if (withInject) {
    auto shapeBlock = context->GetInputShape(IDX_IN_BLOCK_OUT);
    auto shapeHyper = context->GetInputShape(IDX_IN_HYPER_INPUT);
    if (shapeBlock == nullptr || shapeHyper == nullptr) {
      return ge::GRAPH_FAILED;
    }
    const int64_t blockDims = shapeBlock->GetDimNum();
    const int64_t hyperDims = shapeHyper->GetDimNum();
    if (blockDims != dimNum || hyperDims != dimNum) {
      // Both inject inputs share normed's rank; indexing the last dim below
      // would be out of range otherwise.
      return ge::GRAPH_FAILED;
    }
    const int64_t hs = shapeBlock->GetDim(dimNum - 1);
    if (cols > 0 && hs > 0 && ns > 0 &&
        (shapeBlock->GetDim(0) != shapeNormed->GetDim(0) || shapeHyper->GetDim(dimNum - 1) != cols ||
         cols / ns != hs)) {
      return ge::GRAPH_FAILED;
    }
  }

  // mixed: same leading dims as normed, last dim = cols / numStreams.
  *shapeMixed = *shapeNormed;
  if (cols > 0 && ns > 0) {
    shapeMixed->SetDim(dimNum - 1, cols / ns);
  }
  if (withInject) {
    *shapeNewHidden = *shapeNormed;
  } else {
    // Placeholder: the kernel never writes new_hidden in mixer mode; keep the
    // allocation negligible ([leading dims..., 1]).
    *shapeNewHidden = *shapeNormed;
    shapeNewHidden->SetDim(dimNum - 1, 1);
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedHyperconnMixInject(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(IDX_OUT_MIXED, ge::DT_BF16);
  context->SetOutputDataType(IDX_OUT_NEW_HIDDEN, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedHyperconnMixInject)
  .InferShape(InferShapeFusedHyperconnMixInject)
  .InferDataType(InferDataTypeFusedHyperconnMixInject);

}  // namespace ops
