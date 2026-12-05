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

#include "tools/converter/parser/onnx/onnx_qlinear_conv_parser.h"
#include "src/common/log_adapter.h"
#include "tools/converter/parser/onnx/onnx_conv_parser.h"
#include "tools/converter/parser/onnx/onnx_node_parser_registry.h"

namespace mindspore::lite {
namespace {
constexpr int kQLinearConvInputSizeWithoutBias = 8;
constexpr int kQLinearConvInputSizeWithBias = 9;
constexpr int kQLinearConvXIndex = 0;
constexpr int kQLinearConvWIndex = 3;
constexpr int kQLinearConvBiasIndex = 8;
}  // namespace

PrimitiveCPtr OnnxQLinearConvParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  if ((onnx_node.input_size() != kQLinearConvInputSizeWithoutBias &&
       onnx_node.input_size() != kQLinearConvInputSizeWithBias) ||
      onnx_node.output_size() != 1) {
    MS_LOG(ERROR) << "QLinearConv requires 8 or 9 inputs and exactly 1 output, but got " << onnx_node.input_size()
                  << " inputs and " << onnx_node.output_size() << " outputs.";
    return nullptr;
  }

  // Reuse the ordinary ONNX Conv attribute and channel parser with a canonical Conv input list.
  onnx::NodeProto conv_node;
  conv_node.set_op_type("Conv");
  conv_node.add_input(onnx_node.input(kQLinearConvXIndex));
  conv_node.add_input(onnx_node.input(kQLinearConvWIndex));
  if (onnx_node.input_size() == kQLinearConvInputSizeWithBias && !onnx_node.input(kQLinearConvBiasIndex).empty()) {
    conv_node.add_input(onnx_node.input(kQLinearConvBiasIndex));
  }
  for (const auto &attribute : onnx_node.attribute()) {
    *conv_node.add_attribute() = attribute;
  }

  OnnxConvParser conv_parser;
  auto primitive = conv_parser.Parse(onnx_graph, conv_node);
  MS_CHECK_TRUE_RET(primitive != nullptr, nullptr);
  primitive->AddAttr(kOnnxQLinearConv, MakeValue(true));
  return primitive;
}

OnnxNodeRegistrar g_onnxQLinearConvParser("QLinearConv", new OnnxQLinearConvParser());
}  // namespace mindspore::lite
