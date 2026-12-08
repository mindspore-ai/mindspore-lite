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

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input/output indices of FusedModulatedResidualLayerNorm (see the OpDef).
constexpr uint32_t kX1Input = 0;
constexpr uint32_t kOutputCount = 2;  // r (residual), y (normalised)

uint32_t FusedModulatedResidualLayerNormInferShape(InferShapeContext *context) {
  auto x1Shape = context->GetInputShape(kX1Input);
  if (x1Shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  size_t dimNum = x1Shape->GetDimNum();
  if (dimNum == 0) {
    return ge::GRAPH_FAILED;
  }
  // r and y both mirror the full x1 shape; shape inference works on logical
  // dims and the framework derives the storage (NZ fractal) view from the
  // selected format combination on its own.
  for (uint32_t out = 0; out < kOutputCount; ++out) {
    auto outShape = context->GetOutputShape(out);
    if (outShape == nullptr) {
      return ge::GRAPH_FAILED;
    }
    outShape->SetDimNum(dimNum);
    for (size_t d = 0; d < dimNum; ++d) {
      outShape->SetDim(d, x1Shape->GetDim(d));
    }
  }
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedModulatedResidualLayerNormInferDataType(InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const ge::DataType dtype = context->GetInputDataType(kX1Input);
  context->SetOutputDataType(0, dtype);
  context->SetOutputDataType(1, dtype);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_INFERSHAPE(FusedModulatedResidualLayerNorm)
  .InferShape(FusedModulatedResidualLayerNormInferShape)
  .InferDataType(FusedModulatedResidualLayerNormInferDataType);
