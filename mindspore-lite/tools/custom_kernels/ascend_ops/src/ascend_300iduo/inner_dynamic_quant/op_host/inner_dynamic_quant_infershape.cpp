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

#include <cstdint>

#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input/output/attr indices of InnerDynamicQuant, matching the OpDef ports.
constexpr uint32_t kXInput = 0;
constexpr uint32_t kYOutput = 0;
constexpr uint32_t kScaleOutput = 1;
constexpr uint32_t kAttrDstType = 0;

// The unalign / large kernels copy the scale output in 32 B (8 fp32) groups, so
// the declared buffer must cover the row count rounded up to this alignment.
constexpr uint64_t kScaleRowAlign = 8;
// Per-token quantization needs at least one leading (row) dim: x is [rows, H].
constexpr size_t kMinInputRank = 2;

uint32_t InnerDynamicQuantInferShape(InferShapeContext *context) {
  auto xShape = context->GetInputShape(kXInput);
  if (xShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  size_t dimNum = xShape->GetDimNum();
  // Per-token quantization needs at least one leading (row) dim: x is [rows, H].
  if (dimNum < kMinInputRank) {
    return ge::GRAPH_FAILED;
  }
  auto yShape = context->GetOutputShape(kYOutput);
  auto scaleShape = context->GetOutputShape(kScaleOutput);
  if (yShape == nullptr || scaleShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  // y mirrors x.
  yShape->SetDimNum(dimNum);
  for (size_t d = 0; d < dimNum; ++d) {
    yShape->SetDim(d, xShape->GetDim(d));
  }
  // scale is flat [RoundUp8(rows)], rows = product of leading dims. The kernels
  // view x and scale as flat row-major arrays and write scale in 8-row groups,
  // so the declared element count must cover the padded row count.
  uint64_t rows = 1;
  bool rowsUnknown = false;
  for (size_t d = 0; d + 1 < dimNum; ++d) {
    int64_t dim = xShape->GetDim(d);
    if (dim < 0) {
      rowsUnknown = true;
      break;
    }
    uint64_t uDim = static_cast<uint64_t>(dim);
    if (uDim != 0 && rows > UINT64_MAX / uDim) {
      return ge::GRAPH_FAILED;
    }
    rows *= uDim;
  }
  int64_t scaleLen = -1;
  if (!rowsUnknown) {
    if (rows > static_cast<uint64_t>(INT64_MAX) - (kScaleRowAlign - 1)) {
      return ge::GRAPH_FAILED;
    }
    uint64_t padded = (rows + kScaleRowAlign - 1) / kScaleRowAlign * kScaleRowAlign;
    scaleLen = static_cast<int64_t>(padded);
  }
  scaleShape->SetDimNum(1);
  scaleShape->SetDim(0, scaleLen);
  return ge::GRAPH_SUCCESS;
}

uint32_t InnerDynamicQuantInferDataType(InferDataTypeContext *context) {
  DataType yDtype = ge::DT_INT8;
  auto attrs = context->GetAttrs();
  if (attrs != nullptr) {
    auto dstType = attrs->GetAttrPointer<int64_t>(kAttrDstType);
    if (dstType != nullptr && *dstType != static_cast<int64_t>(ge::DT_INT8)) {
      // The 310P kernel only emits int8; reject other dst_type values early.
      return ge::GRAPH_FAILED;
    }
  }
  context->SetOutputDataType(kYOutput, yDtype);
  context->SetOutputDataType(kScaleOutput, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_INFERSHAPE(InnerDynamicQuant)
  .InferShape(InnerDynamicQuantInferShape)
  .InferDataType(InnerDynamicQuantInferDataType);
