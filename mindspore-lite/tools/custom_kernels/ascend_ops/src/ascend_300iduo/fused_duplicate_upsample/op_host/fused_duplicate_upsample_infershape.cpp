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
constexpr uint32_t kXInput = 0;
constexpr uint32_t kYOutput = 0;
constexpr size_t kAttrOh = 0;
constexpr size_t kAttrOw = 1;
constexpr size_t kAttrLh = 2;
constexpr size_t kAttrLw = 3;
constexpr size_t kAttrMode = 4;
constexpr int64_t kModePlain = 0;
constexpr int64_t kModeSel = 1;
constexpr int64_t kModeHalf = 2;
constexpr size_t kRankNchw = 4;
constexpr size_t kRankNc1hwc0 = 5;
constexpr size_t kChannelDim = 1;
constexpr size_t kDimH = 2;
constexpr size_t kDimW = 3;
constexpr int64_t kSpatialScale = 2;

int64_t AttrInt(const RuntimeAttrs *attrs, size_t index, int64_t dflt) {
  if (attrs == nullptr || index >= attrs->GetAttrNum()) {
    return dflt;
  }
  const int64_t *p = attrs->GetAttrPointer<int64_t>(index);
  return (p == nullptr) ? dflt : *p;
}

// #lizard forgives
uint32_t FusedDuplicateUpsampleInferShape(InferShapeContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  if (xShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  size_t dimNum = xShape->GetDimNum();
  // Logical NCHW (4D): [N,C,H,W]; or NC1HWC0 storage (5D): [N,C1,H,W,16].
  // In both layouts H and W are dims 2 and 3.  Mode 1/2 halve the channel
  // dimension (dim 1); all modes double the cropped spatial window.
  if (dimNum != kRankNchw && dimNum != kRankNc1hwc0) {
    return ge::GRAPH_FAILED;
  }
  auto yShape = context->GetOutputShape(kYOutput);
  if (yShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const RuntimeAttrs *attrs = context->GetAttrs();
  const int64_t srcH = xShape->GetDim(kDimH);
  const int64_t srcW = xShape->GetDim(kDimW);
  const int64_t oh = AttrInt(attrs, kAttrOh, 0);
  const int64_t ow = AttrInt(attrs, kAttrOw, 0);
  int64_t lh = AttrInt(attrs, kAttrLh, 0);
  int64_t lw = AttrInt(attrs, kAttrLw, 0);
  const int64_t mode = AttrInt(attrs, kAttrMode, kModePlain);
  if (mode != kModePlain && mode != kModeSel && mode != kModeHalf) {
    return ge::GRAPH_FAILED;
  }
  if (lh == 0) {
    lh = srcH;
  }
  if (lw == 0) {
    lw = srcW;
  }
  if (oh < 0 || ow < 0 || lh <= 0 || lw <= 0 || oh + lh > srcH || ow + lw > srcW) {
    return ge::GRAPH_FAILED;
  }
  yShape->SetDimNum(dimNum);
  for (size_t d = 0; d < dimNum; ++d) {
    int64_t v = xShape->GetDim(d);
    if (d == kChannelDim && mode != kModePlain) {
      v /= kSpatialScale;
    } else if (d == kDimH) {
      v = kSpatialScale * lh;
    } else if (d == kDimW) {
      v = kSpatialScale * lw;
    }
    yShape->SetDim(d, v);
  }
  return ge::GRAPH_SUCCESS;
}

uint32_t FusedDuplicateUpsampleInferDataType(InferDataTypeContext *context) {
  context->SetOutputDataType(kYOutput, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_INFERSHAPE(FusedDuplicateUpsample)
  .InferShape(FusedDuplicateUpsampleInferShape)
  .InferDataType(FusedDuplicateUpsampleInferDataType);
