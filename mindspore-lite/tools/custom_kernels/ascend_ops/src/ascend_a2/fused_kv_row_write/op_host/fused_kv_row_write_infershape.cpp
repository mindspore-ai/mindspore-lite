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

/* fused_kv_row_write_infershape.cpp InferShape/InferDataType for
 * FusedKvRowWrite.  The op has no outputs (it mutates the stores in place), so
 * both callbacks are no-ops that only validate the context. */

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeFusedKvRowWrite(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedKvRowWrite(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedKvRowWrite).InferShape(InferShapeFusedKvRowWrite).InferDataType(InferDataTypeFusedKvRowWrite);

}  // namespace ops
