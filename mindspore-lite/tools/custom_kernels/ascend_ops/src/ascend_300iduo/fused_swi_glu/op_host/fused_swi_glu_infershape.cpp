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
// Input/output indices of FusedSwiGlu (see fused_swi_glu.cpp).
constexpr uint32_t kGateInput = 0;
constexpr uint32_t kYOutput = 0;
// gert::Shape stores the dims in a fixed-capacity array; dynamic rank makes
// dimNum controlled by the upstream graph, so reject ranks that cannot fit
// before SetDimNum/SetDim.
constexpr size_t kMaxDimNum = 8;

uint32_t FusedSwiGluInferShape(InferShapeContext *context) {
  auto gateShape = context->GetInputShape(kGateInput);
  if (gateShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  size_t dimNum = gateShape->GetDimNum();
  if (dimNum == 0 || dimNum > kMaxDimNum) {
    return ge::GRAPH_FAILED;
  }
  // y mirrors the full gate shape: silu(gate)*up is element-wise.
  auto yShape = context->GetOutputShape(kYOutput);
  if (yShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  yShape->SetDimNum(dimNum);
  for (size_t d = 0; d < dimNum; ++d) {
    yShape->SetDim(d, gateShape->GetDim(d));
  }
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedSwiGluInferDataType(InferDataTypeContext *context) {
  context->SetOutputDataType(kYOutput, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_INFERSHAPE(FusedSwiGlu).InferShape(FusedSwiGluInferShape).InferDataType(FusedSwiGluInferDataType);
