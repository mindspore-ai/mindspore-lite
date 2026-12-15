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
// Input/output indices of FusedQKNormRopeInterleaved (see the .cpp OpDef).
constexpr uint32_t kXInput = 0;
constexpr uint32_t kGammaInput = 1;
constexpr uint32_t kYOutput = 0;
// Attribute indices in declaration order.
constexpr size_t kAttrNumHeads = 0;
constexpr size_t kAttrHeadDim = 1;
constexpr size_t kXRank = 3;  // x is [B, S, H]
constexpr size_t kXDimB = 0;
constexpr size_t kXDimS = 1;
constexpr size_t kXDimH = 2;
constexpr size_t kYRank = 4;  // y is [B, Nh, S, D]
constexpr size_t kYDimB = 0;
constexpr size_t kYDimNh = 1;
constexpr size_t kYDimS = 2;
constexpr size_t kYDimD = 3;

// Attribute lookup that tolerates a short/absent attribute list. GE builds the
// gert::RuntimeAttrs of a custom node atomically: when ONE OpDef-declared
// attribute is missing from the node the whole list comes back with length 0
// (not a partial list). The Qwen-Image export does exactly that (its Custom
// node carries head_dim/epsilon/interleaved but no num_heads), so an
// attr-only inference dies with "the index 0 out of range 0". Treat the
// attributes as advisory and derive Nh/D from the tensor shapes instead; an
// attribute that IS present is still cross-checked.
template <typename T>
const T *AttrPtr(const RuntimeAttrs *attrs, size_t index) {
  if (attrs == nullptr || index >= attrs->GetAttrNum()) {
    return nullptr;
  }
  return attrs->GetAttrPointer<T>(index);
}

// head_dim: gamma is [D]; a positive attribute value must agree with it
// (0 = "derive from the shapes", which is what an export that omits the
// attribute gets as its default).
bool ResolveHeadDim(const gert::Shape &gammaShape, const int64_t *dAttr, int64_t &d) {
  d = (gammaShape.GetDimNum() == 1) ? gammaShape.GetDim(0) : -1;
  if (dAttr == nullptr) {
    return true;
  }
  if (*dAttr < 0 || (d > 0 && *dAttr > 0 && d != *dAttr)) {
    return false;
  }
  if (*dAttr > 0) {
    d = *dAttr;
  }
  return true;
}

// num_heads: H = Nh*D; a positive attribute value must agree with it.
bool ResolveNumHeads(int64_t h, int64_t d, const int64_t *nhAttr, int64_t &nh) {
  nh = -1;
  if (h > 0) {
    if (d <= 0 || h % d != 0) {
      return false;  // contradicts H = Nh*D
    }
    nh = h / d;
  }
  if (nhAttr == nullptr) {
    return true;
  }
  if (*nhAttr < 0 || (nh > 0 && *nhAttr > 0 && nh != *nhAttr)) {
    return false;
  }
  if (*nhAttr > 0) {
    nh = *nhAttr;
  }
  return true;
}

// x [B, S, H] -> y [B, Nh, S, D] with H = Nh*D. D comes from gamma [D] (the
// per-channel qk_norm weight) and Nh = H/D, so the num_heads/head_dim
// attributes (optional, 0 = "derive") are only consulted when the shapes leave
// a dimension dynamic; a value > 0 is a cross-check. The tiling
// function re-derives the same values and is the real gate (D must be 128).
uint32_t FusedQKNormRopeInterleavedInferShape(InferShapeContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  auto gammaShape = context->GetInputShape(kGammaInput);
  if (xShape == nullptr || gammaShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto yShape = context->GetOutputShape(kYOutput);
  if (yShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  // The per-channel qk_norm weight is [D]; the rank is part of the contract and
  // is checked unconditionally so a [1, D] gamma cannot be rescued by head_dim.
  if (gammaShape->GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }
  const size_t rank = xShape->GetDimNum();
  if (rank != kXRank) {
    // The operator contract is [B, S, H]; keep it explicit rather than guessing.
    return ge::GRAPH_FAILED;
  }
  const int64_t b = xShape->GetDim(kXDimB);
  const int64_t s = xShape->GetDim(kXDimS);
  const int64_t h = xShape->GetDim(kXDimH);

  auto attrs = context->GetAttrs();
  const int64_t *nhAttr = AttrPtr<int64_t>(attrs, kAttrNumHeads);
  const int64_t *dAttr = AttrPtr<int64_t>(attrs, kAttrHeadDim);

  int64_t d = -1;
  if (!ResolveHeadDim(*gammaShape, dAttr, d) || d <= 0) {
    return ge::GRAPH_FAILED;  // neither gamma's dim nor the attribute is known
  }
  int64_t nh = -1;
  if (!ResolveNumHeads(h, d, nhAttr, nh) || nh <= 0) {
    return ge::GRAPH_FAILED;
  }

  yShape->SetDimNum(kYRank);
  yShape->SetDim(kYDimB, b);
  yShape->SetDim(kYDimNh, nh);
  yShape->SetDim(kYDimS, s);
  yShape->SetDim(kYDimD, d);
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedQKNormRopeInterleavedInferDataType(InferDataTypeContext *context) {
  context->SetOutputDataType(kYOutput, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace {
IMPL_OP_INFERSHAPE(FusedQKNormRopeInterleaved)
  .InferShape(FusedQKNormRopeInterleavedInferShape)
  .InferDataType(FusedQKNormRopeInterleavedInferDataType);
}  // namespace
