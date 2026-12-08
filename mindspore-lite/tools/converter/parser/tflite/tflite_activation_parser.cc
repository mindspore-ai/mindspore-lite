/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/tflite/tflite_activation_parser.h"
#include <memory>
#include <vector>
#include "tools/converter/parser/tflite/tflite_util.h"
#include "src/common/ops/primitive/prelu_fusion.h"
#include "src/common/ops/primitive/activation.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr TfliteReluParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                      const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                      const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::RELU);
  prim->set_min_val(0);
  prim->set_max_val(FLT_MAX);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteRelu6Parser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                       const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                       const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::RELU6);
  prim->set_min_val(0);
  prim->set_max_val(kValueThreshold6);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteLeakyReluParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                           const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                           const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::LEAKY_RELU);

  const auto &tflite_attr = tflite_op->builtin_options.AsLeakyReluOptions();
  MS_CHECK_TRUE_MSG(tflite_attr != nullptr, nullptr, "Get LeakyRelu attr failed.");
  prim->set_alpha(tflite_attr->alpha);

  return prim->GetPrim();
}

PrimitiveCPtr TflitePReLUParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                       const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                       const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_CHECK_GE(tflite_op->inputs.size(), C2NUM, nullptr);

  auto prim = std::make_unique<ops::PReLUFusion>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  MS_CHECK_TRUE_RET(static_cast<size_t>(tflite_op->inputs.at(SECOND_INPUT)) < tflite_subgraph->tensors.size(), nullptr);
  const auto &slope_tensor = tflite_subgraph->tensors.at(tflite_op->inputs.at(SECOND_INPUT));
  if (slope_tensor == nullptr) {
    MS_LOG(ERROR) << "slope tensor is nullptr";
    return nullptr;
  }

  size_t slope_count = 1;
  for (const auto &dim : slope_tensor->shape) {
    MS_CHECK_TRUE_RET(dim >= 0, nullptr);
    const size_t dim_size = static_cast<size_t>(dim);
    MS_CHECK_TRUE_RET(!SIZE_MUL_OVERFLOW(slope_count, dim_size), nullptr);
    slope_count *= dim_size;
  }
  prim->set_channel_shared(slope_count == 1);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteTanhParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                      const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                      const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::TANH);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteHardSwishParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                           const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                           const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::HSWISH);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteLogisticParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                          const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                          const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::SIGMOID);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteEluParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                     const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                     const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::ELU);
  prim->set_alpha(1.0);

  return prim->GetPrim();
}

PrimitiveCPtr TfliteGeluParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                      const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                      const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::GELU);
  bool approximate = false;
  // TFLite GELU carries an `approximate` bool option (GeluOptions). Map it onto the
  // Activation primitive's approximate flag so erf/tanh dispatch honours the model's mode.
  const auto &tflite_attr = tflite_op->builtin_options.AsGeluOptions();
  if (tflite_attr != nullptr) {
    approximate = tflite_attr->approximate;
  }
  prim->set_approximate(approximate);

  return prim->GetPrim();
}

TfliteNodeRegister g_TfliteReluParser(tflite::BuiltinOperator_RELU, new TfliteReluParser());
TfliteNodeRegister g_TfliteRelu6Parser(tflite::BuiltinOperator_RELU6, new TfliteRelu6Parser());
TfliteNodeRegister g_TflitePReLUParser(tflite::BuiltinOperator_PRELU, new TflitePReLUParser());
TfliteNodeRegister g_TfliteLeakyReluParser(tflite::BuiltinOperator_LEAKY_RELU, new TfliteLeakyReluParser());
TfliteNodeRegister g_TfliteTanhParser(tflite::BuiltinOperator_TANH, new TfliteTanhParser());
TfliteNodeRegister g_TfliteSwishParser(tflite::BuiltinOperator_HARD_SWISH, new TfliteHardSwishParser());
TfliteNodeRegister g_tfliteLogisticParser(tflite::BuiltinOperator_LOGISTIC, new TfliteLogisticParser());
TfliteNodeRegister g_tfliteEluParser(tflite::BuiltinOperator_ELU, new TfliteEluParser());
TfliteNodeRegister g_tfliteGeluParser(tflite::BuiltinOperator_GELU, new TfliteGeluParser());
}  // namespace lite
}  // namespace mindspore
