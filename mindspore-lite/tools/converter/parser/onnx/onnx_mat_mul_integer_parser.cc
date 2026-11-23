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

#include "tools/converter/parser/onnx/onnx_mat_mul_integer_parser.h"
#include <memory>
#include "nnacl_c/op_base.h"
#include "src/common/ops/primitive/mat_mul_integer.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxMatMulIntegerParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  (void)onnx_graph;
  if (onnx_node.input_size() < TWO_TENSOR || onnx_node.input_size() > FOUR_TENSOR) {
    MS_LOG(ERROR) << "MatMulInteger expects two required and at most two optional inputs.";
    return nullptr;
  }
  if (onnx_node.input(FIRST_INPUT).empty() || onnx_node.input(SECOND_INPUT).empty()) {
    MS_LOG(ERROR) << "MatMulInteger A and B inputs must not be empty.";
    return nullptr;
  }
  if (onnx_node.attribute_size() != 0) {
    MS_LOG(ERROR) << "MatMulInteger does not define attributes.";
    return nullptr;
  }

  auto prim = std::make_unique<ops::MatMulInteger>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  const bool has_a_zero_point = onnx_node.input_size() > THIRD_INPUT && !onnx_node.input(THIRD_INPUT).empty();
  const bool has_b_zero_point = onnx_node.input_size() > FOURTH_INPUT && !onnx_node.input(FOURTH_INPUT).empty();
  prim->set_has_a_zero_point(has_a_zero_point);
  prim->set_has_b_zero_point(has_b_zero_point);
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxMatMulIntegerParser("MatMulInteger", new OnnxMatMulIntegerParser());
}  // namespace lite
}  // namespace mindspore
