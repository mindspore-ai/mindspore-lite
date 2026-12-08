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
// Input/output indices of FusedAddRmsNormMixed (see fused_add_rms_norm_mixed.cpp).
constexpr uint32_t kXInput = 0;
constexpr uint32_t kResidualInput = 1;
constexpr uint32_t kGammaInput = 2;
constexpr uint32_t kYOutput = 0;
constexpr uint32_t kResidualOutOutput = 1;
// A row-reducing op needs at least a row axis and the reduced axis.
constexpr size_t kMinRank = 2;
// gamma is kept resident in the kernel's 8 KB fp32 staging buffer.
constexpr int64_t kMaxD = 8 * 1024 / static_cast<int64_t>(sizeof(float));

uint32_t FusedAddRmsNormMixedInferShape(InferShapeContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  auto resShape = context->GetInputShape(kResidualInput);
  auto gammaShape = context->GetInputShape(kGammaInput);
  if (xShape == nullptr || resShape == nullptr || gammaShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const size_t dimNum = xShape->GetDimNum();
  // The op reduces over the last dim; rank 0/1 has no row structure.
  if (dimNum < kMinRank || resShape->GetDimNum() != dimNum) {
    return ge::GRAPH_FAILED;
  }
  for (size_t d = 0; d < dimNum; ++d) {
    if (xShape->GetDim(d) != resShape->GetDim(d)) {
      return ge::GRAPH_FAILED;
    }
  }
  // gamma is [D] and must match the reduced last dim (a dynamic -1 is allowed).
  if (gammaShape->GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }
  const int64_t gammaDim = gammaShape->GetDim(0);
  const int64_t lastDim = xShape->GetDim(dimNum - 1);
  // Dynamic dims are -1 at this stage; only a concrete dim can exceed the cap.
  if (lastDim > kMaxD || gammaDim > kMaxD) {
    return ge::GRAPH_FAILED;
  }
  if (gammaDim > 0 && lastDim > 0 && gammaDim != lastDim) {
    return ge::GRAPH_FAILED;
  }
  auto yShape = context->GetOutputShape(kYOutput);
  auto resOutShape = context->GetOutputShape(kResidualOutOutput);
  if (yShape == nullptr || resOutShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  yShape->SetDimNum(dimNum);
  resOutShape->SetDimNum(dimNum);
  for (size_t d = 0; d < dimNum; ++d) {
    yShape->SetDim(d, xShape->GetDim(d));
    resOutShape->SetDim(d, xShape->GetDim(d));
  }
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedAddRmsNormMixedInferDataType(InferDataTypeContext *context) {
  context->SetOutputDataType(kYOutput, ge::DT_FLOAT16);
  context->SetOutputDataType(kResidualOutOutput, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_INFERSHAPE(FusedAddRmsNormMixed)
  .InferShape(FusedAddRmsNormMixedInferShape)
  .InferDataType(FusedAddRmsNormMixedInferDataType);
