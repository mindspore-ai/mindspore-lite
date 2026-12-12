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
#include <memory>
#include "common/common_test.h"
#include "tools/converter/parser/onnx/onnx_scatter_elements_parser.h"

namespace mindspore {
namespace {
void AddInputType(onnx::GraphProto *graph, const char *name, onnx::TensorProto_DataType type) {
  auto *input = graph->add_input();
  input->set_name(name);
  input->mutable_type()->mutable_tensor_type()->set_elem_type(type);
}

void AddValueInfoType(onnx::GraphProto *graph, const char *name, onnx::TensorProto_DataType type) {
  auto *value_info = graph->add_value_info();
  value_info->set_name(name);
  value_info->mutable_type()->mutable_tensor_type()->set_elem_type(type);
}

void AddInitializerType(onnx::GraphProto *graph, const char *name, onnx::TensorProto_DataType type) {
  auto *initializer = graph->add_initializer();
  initializer->set_name(name);
  initializer->set_data_type(type);
}

void AddScatterElementsNode(onnx::GraphProto *graph, int input_num = 3) {
  const char *const input_names[] = {"data", "indices", "updates"};
  auto *node = graph->add_node();
  node->set_name("scatter_elements_node");
  node->set_op_type("ScatterElements");
  for (int i = 0; i < input_num; ++i) {
    node->add_input(input_names[i]);
  }
}

auto ParseNode(onnx::GraphProto *graph) {
  lite::OnnxScatterElementsParser parser;
  return parser.Parse(*graph, graph->node(0));
}
}  // namespace

class OnnxScatterElementsParserTest : public mindspore::CommonTest {
 public:
  OnnxScatterElementsParserTest() = default;
};

// The element type can be declared in the graph input or in the value_info.
TEST_F(OnnxScatterElementsParserTest, ParseFp32ReturnsValid) {
  onnx::GraphProto graph;
  AddInputType(&graph, "data", onnx::TensorProto_DataType_FLOAT);
  AddValueInfoType(&graph, "updates", onnx::TensorProto_DataType_FLOAT);
  AddScatterElementsNode(&graph);

  ASSERT_NE(ParseNode(&graph), nullptr);
}

// The element type can also be declared by a constant initializer.
TEST_F(OnnxScatterElementsParserTest, ParseInt32ReturnsValid) {
  onnx::GraphProto graph;
  AddInitializerType(&graph, "data", onnx::TensorProto_DataType_INT32);
  AddInputType(&graph, "updates", onnx::TensorProto_DataType_INT32);
  AddScatterElementsNode(&graph);

  ASSERT_NE(ParseNode(&graph), nullptr);
}

TEST_F(OnnxScatterElementsParserTest, ParseFp16ReturnsNull) {
  onnx::GraphProto graph;
  AddInputType(&graph, "data", onnx::TensorProto_DataType_FLOAT16);
  AddInputType(&graph, "updates", onnx::TensorProto_DataType_FLOAT16);
  AddScatterElementsNode(&graph);

  ASSERT_EQ(ParseNode(&graph), nullptr);
}

TEST_F(OnnxScatterElementsParserTest, ParseFp64ReturnsNull) {
  onnx::GraphProto graph;
  AddInputType(&graph, "data", onnx::TensorProto_DataType_DOUBLE);
  AddInputType(&graph, "updates", onnx::TensorProto_DataType_DOUBLE);
  AddScatterElementsNode(&graph);

  ASSERT_EQ(ParseNode(&graph), nullptr);
}

TEST_F(OnnxScatterElementsParserTest, ParseInt64ReturnsNull) {
  onnx::GraphProto graph;
  AddInputType(&graph, "data", onnx::TensorProto_DataType_INT64);
  AddInputType(&graph, "updates", onnx::TensorProto_DataType_INT64);
  AddScatterElementsNode(&graph);

  ASSERT_EQ(ParseNode(&graph), nullptr);
}

// Data and updates must share the same element type even when both are supported.
TEST_F(OnnxScatterElementsParserTest, ParseTypeMismatchReturnsNull) {
  onnx::GraphProto graph;
  AddInputType(&graph, "data", onnx::TensorProto_DataType_FLOAT);
  AddInputType(&graph, "updates", onnx::TensorProto_DataType_INT32);
  AddScatterElementsNode(&graph);

  ASSERT_EQ(ParseNode(&graph), nullptr);
}

// A node with fewer than three inputs cannot be a valid ScatterElements.
TEST_F(OnnxScatterElementsParserTest, ParseTooFewInputsReturnsNull) {
  onnx::GraphProto graph;
  AddInputType(&graph, "data", onnx::TensorProto_DataType_FLOAT);
  AddScatterElementsNode(&graph, 2);

  ASSERT_EQ(ParseNode(&graph), nullptr);
}
}  // namespace mindspore
