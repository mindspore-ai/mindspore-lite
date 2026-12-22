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
// Input/output indices of FusedModulatedResidualLayerNormNz (see the OpDef).
constexpr uint32_t kX1Input = 0;
constexpr uint32_t kROutput = 0;
constexpr uint32_t kYOutput = 1;

uint32_t FusedModulatedResidualLayerNormNzInferShape(InferShapeContext *context) {
  auto x1Shape = context->GetInputShape(kX1Input);
  if (x1Shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const size_t dimNum = x1Shape->GetDimNum();
  if (dimNum == 0) {
    return ge::GRAPH_FAILED;
  }
  // r and y carry the logical x1 shape; the framework derives the NZ storage
  // view of y from the FRACTAL_NZ format declared in the OpDef.
  auto rShape = context->GetOutputShape(kROutput);
  auto yShape = context->GetOutputShape(kYOutput);
  if (rShape == nullptr || yShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  rShape->SetDimNum(dimNum);
  yShape->SetDimNum(dimNum);
  for (size_t d = 0; d < dimNum; ++d) {
    const int64_t dim = x1Shape->GetDim(d);
    rShape->SetDim(d, dim);
    yShape->SetDim(d, dim);
  }
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedModulatedResidualLayerNormNzInferDataType(InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(kROutput, ge::DT_FLOAT16);
  context->SetOutputDataType(kYOutput, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_INFERSHAPE(FusedModulatedResidualLayerNormNz)
  .InferShape(FusedModulatedResidualLayerNormNzInferShape)
  .InferDataType(FusedModulatedResidualLayerNormNzInferDataType);
