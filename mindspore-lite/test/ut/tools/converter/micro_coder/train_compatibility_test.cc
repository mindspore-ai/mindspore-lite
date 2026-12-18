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

#include <gtest/gtest.h>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include "schema/inner/model_generated.h"
#include "tools/converter/config_parser/train_param_parser.h"
#include "tools/converter/micro/coder/generator/component/common_component.h"
#include "tools/converter/micro/coder/generator/component/component.h"
#include "tools/converter/micro/coder/opcoders/parallel.h"
#include "tools/converter/micro/coder/train/train_session.h"

namespace mindspore::lite::micro {
namespace {
using Sections = std::map<std::string, std::map<std::string, std::string>>;

class MicroTrainCompatibilityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config->set_code_mode(CodeMode::Train);
    config->set_target(kX86);
    config->set_dynamic_shape(false);
    config->set_graph_inputs_shape_infos({});
    config->set_allocate_memory_type(AllocateMemoryType::kDynamic);
    config->set_train_param({});
  }

  void TearDown() override {
    config->set_code_mode(mode);
    config->set_target(target);
    config->set_dynamic_shape(dynamic);
    config->set_graph_inputs_shape_infos(shapes);
    config->set_allocate_memory_type(allocation);
    config->set_train_param(params);
  }

  Configurator *config = Configurator::GetInstance();

 private:
  const CodeMode mode = config->code_mode();
  const Target target = config->target();
  const bool dynamic = config->dynamic_shape();
  const decltype(MicroParam::graph_inputs_shape_infos) shapes = config->graph_inputs_shape_infos();
  const AllocateMemoryType allocation = config->allocate_memory_type();
  const MicroTrainParam params = config->train_param();
};

TEST_F(MicroTrainCompatibilityTest, OmittedTrainSectionUsesLegacyGraph) {
  Sections sections{{"micro_param", {{"enable_micro", "true"}, {"target", "x86"}, {"codegen_mode", "Train"}}}};
  ConfigFileParser parser;
  ASSERT_EQ(parser.ParseConfigParam(&sections), RET_OK);
  MicroTrainParam train;
  EXPECT_EQ(parser.GetMicroParamString().codegen_mode, "Train");
  train.train_mode = TrainMode::kFp32;
  ASSERT_EQ(TrainParamParser().ParseTrainParam(parser.GetTrainParamString(), &train), RET_OK);
  EXPECT_EQ(train.train_mode, TrainMode::kNone);
  config->set_train_param(train);
  EXPECT_TRUE(config->uses_legacy_train_graph());
  config->set_code_mode(CodeMode::Inference);
  EXPECT_FALSE(config->uses_legacy_train_graph());
}

TEST_F(MicroTrainCompatibilityTest, ExplicitFp32SelectsNewTrainingPath) {
  Sections sections{{"train",
                     {{"train_mode", "fp32"},
                      {"loss", "softmax_cross_entropy"},
                      {"label_tensor_name", "target"},
                      {"optimizer", "adam"},
                      {"learning_rate", "0.01"},
                      {"batch_size", "1"}}}};
  ConfigFileParser parser;
  ASSERT_EQ(parser.ParseConfigParam(&sections), RET_OK);
  MicroTrainParam train;
  ASSERT_EQ(TrainParamParser().ParseTrainParam(parser.GetTrainParamString(), &train), RET_OK);
  EXPECT_EQ(train.train_mode, TrainMode::kFp32);
  EXPECT_EQ(train.loss, LossType::kSoftmaxCrossEntropy);
  EXPECT_EQ(train.optimizer, OptimizerType::kAdam);
  EXPECT_FLOAT_EQ(train.learning_rate, 0.01f);
  config->set_train_param(train);
  EXPECT_FALSE(config->uses_legacy_train_graph());
}

TEST_F(MicroTrainCompatibilityTest, EmptyTrainSectionIsInvalid) {
  Sections sections{{"train", {}}};
  ConfigFileParser parser;
  ASSERT_EQ(parser.ParseConfigParam(&sections), RET_OK);
  auto train_string = parser.GetTrainParamString();
  ASSERT_TRUE(train_string.configured);
  MicroTrainParam train;
  EXPECT_EQ(TrainParamParser().ParseTrainParam(train_string, &train), RET_INPUT_PARAM_INVALID);
}

struct ScopedCoderGlobals {
  ~ScopedCoderGlobals() {
    FreeGlobalVariable();
    FreeThread();
  }
};

void PackForwardGraph(flatbuffers::FlatBufferBuilder *builder) {
  schema::MetaGraphT graph;
  graph.name = "forward";
  graph.inputIndex = {0};
  graph.outputIndex = {1};
  for (const auto *name : {"input", "output"}) {
    auto tensor = std::make_unique<schema::TensorT>();
    tensor->name = name;
    tensor->dims = {1, 2};
    tensor->dataType = kNumberTypeFloat32;
    tensor->format = schema::Format_NHWC;
    tensor->nodeType = NodeType_Parameter;
    graph.allTensors.push_back(std::move(tensor));
  }
  auto node = std::make_unique<schema::CNodeT>();
  node->name = "relu";
  node->inputIndex = graph.inputIndex;
  node->outputIndex = graph.outputIndex;
  node->primitive = std::make_unique<schema::PrimitiveT>();
  schema::ActivationT activation;
  activation.activation_type = schema::ActivationType_RELU;
  node->primitive->value.Set(activation);
  graph.nodes.push_back(std::move(node));
  schema::FinishMetaGraphBuffer(*builder, schema::MetaGraph::Pack(*builder, &graph));
}

TEST_F(MicroTrainCompatibilityTest, LegacyRejectsForwardGraphWithoutOptimizer) {
  ScopedCoderGlobals globals;
  flatbuffers::FlatBufferBuilder builder;
  PackForwardGraph(&builder);
  auto size = static_cast<int>(builder.GetSize());
  {
    CoderSession forward;
    ASSERT_EQ(forward.Init(builder.GetBufferPointer(), size, 0, true, false), RET_OK);
    ASSERT_EQ(forward.Build(), RET_OK);
  }
  CoderTrainSession session;
  ASSERT_TRUE(config->uses_legacy_train_graph());
  ASSERT_EQ(session.Init(builder.GetBufferPointer(), size, 0, true, false), RET_OK);
  EXPECT_EQ(session.Build(), RET_NOT_SUPPORT);
}

TEST_F(MicroTrainCompatibilityTest, StaticResizeWithoutTemplatesDoesNotLogError) {
  ScopedCoderGlobals globals;
  InitGlobalVariable(0);
  ShapeInfoContainer shape_info;
  auto ctx = std::make_unique<CoderContext>(0);
  ctx->set_shape_info_container(&shape_info);
  ASSERT_TRUE(ctx->shape_templates().empty());
  // The dynamic case verifies that the same capture detects a missing template error.
  for (bool is_dynamic : {false, true}) {
    config->set_dynamic_shape(is_dynamic);
    std::ostringstream code;
    std::ofstream stream;
    auto *old = static_cast<std::ostream &>(stream).rdbuf(code.rdbuf());
    testing::internal::CaptureStderr();
    CodeMSModelResize(stream, ctx, *config);
    auto captured_stderr = testing::internal::GetCapturedStderr();
    static_cast<std::ostream &>(stream).rdbuf(old);
    EXPECT_NE(code.str().find("return kMSStatusLiteNotSupport;"), std::string::npos);
    EXPECT_EQ(captured_stderr.find("shape_templates is empty") != std::string::npos, is_dynamic);
  }
}

TEST_F(MicroTrainCompatibilityTest, LegacyPredictUsesEvalOutputs) {
  ScopedCoderGlobals globals;
  InitGlobalVariable(0);
  DynamicMemManager manager;
  Tensor input(kNumberTypeFloat32, {1});
  input.set_tensor_name("input");
  Tensor loss(kNumberTypeFloat32, {1});
  Tensor update(kNumberTypeFloat32, {1});
  Tensor prediction(kNumberTypeInt32, {1});
  auto ctx = std::make_unique<CoderContext>(0);
  ctx->set_dynamic_mem_manager(&manager);
  ctx->set_graph_inputs({&input});
  ctx->set_graph_outputs({&loss, &update});
  ctx->set_graph_eval_outputs({&prediction});
  ctx->set_tensor_map({{&loss, "loss_addr"}, {&update, "update_addr"}, {&prediction, "prediction_addr"}});
  std::ostringstream code;
  std::ofstream stream;
  auto *old = static_cast<std::ostream &>(stream).rdbuf(code.rdbuf());
  CodeMSModelPredict(stream, ctx, *config);
  CodeCopyOutputsImplement(stream, ctx, *config);
  static_cast<std::ostream &>(stream).rdbuf(old);
  const auto text = code.str();
  EXPECT_NE(text.find("if (micro_model->train_mode) return kMSStatusLiteNotSupport;"), std::string::npos);
  EXPECT_NE(text.find("outputs->handle_num < 1"), std::string::npos);
  EXPECT_NE(text.find("cur_out_types[1] = {" + std::to_string(kNumberTypeInt32)), std::string::npos);
  EXPECT_NE(text.find("buffer[1] = {(unsigned char *)prediction_addr"), std::string::npos);
  EXPECT_EQ(text.find("loss_addr"), std::string::npos);
}

int BuildLegacyEvalChain(bool depends_on_loss) {
  schema::MetaGraphT graph;
  graph.name = "eval_chain";
  graph.inputIndex = {0};
  graph.outputIndex = {3};
  for (const auto *name : {"input", "first", "middle", "output", "update"}) {
    auto tensor = std::make_unique<schema::TensorT>();
    tensor->name = name;
    tensor->dims = {1};
    tensor->dataType = kNumberTypeFloat32;
    tensor->format = schema::Format_NHWC;
    tensor->nodeType = NodeType_Parameter;
    graph.allTensors.push_back(std::move(tensor));
  }
  // Legacy loss detection uses the node name. Keep the topology identical in both cases.
  for (const auto *name : {depends_on_loss ? "_loss_fn/relu" : "forward", "middle", "output"}) {
    auto node = std::make_unique<schema::CNodeT>();
    auto index = static_cast<uint32_t>(graph.nodes.size());
    node->name = name;
    node->inputIndex = {index};
    node->outputIndex = {index + 1};
    node->primitive = std::make_unique<schema::PrimitiveT>();
    schema::ActivationT activation;
    activation.activation_type = schema::ActivationType_RELU;
    node->primitive->value.Set(activation);
    graph.nodes.push_back(std::move(node));
  }
  auto adam = std::make_unique<schema::CNodeT>();
  adam->name = "adam";
  adam->inputIndex.assign(10, 0);
  adam->outputIndex = {4};
  adam->primitive = std::make_unique<schema::PrimitiveT>();
  adam->primitive->value.Set(schema::AdamT{});
  graph.nodes.push_back(std::move(adam));
  flatbuffers::FlatBufferBuilder builder;
  schema::FinishMetaGraphBuffer(builder, schema::MetaGraph::Pack(builder, &graph));
  CoderTrainSession session;
  int ret = session.Init(builder.GetBufferPointer(), static_cast<int>(builder.GetSize()), 0, true, false);
  return ret == RET_OK ? session.Build() : ret;
}

TEST_F(MicroTrainCompatibilityTest, LegacyEvalRejectsIndirectLossDependency) {
  ScopedCoderGlobals globals;
  ASSERT_EQ(BuildLegacyEvalChain(false), RET_OK);
  EXPECT_EQ(BuildLegacyEvalChain(true), RET_NOT_SUPPORT);
}
}  // namespace
}  // namespace mindspore::lite::micro
