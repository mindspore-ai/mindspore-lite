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

#include "tools/converter/parser/onnx/onnx_activation_parser.h"
#include <algorithm>
#include <memory>
#include <vector>
#include "include/securec.h"
#include "src/common/ops/primitive/prelu_fusion.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "src/common/ops/primitive/activation.h"
#include "nnacl_c/op_base.h"
#include "infer/softplus.h"
#include "infer/selu.h"
#include "infer/ops_func_impl/hswish.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxReluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::RELU);
  prim->set_min_val(0);
  prim->set_max_val(FLT_MAX);

  return prim->GetPrim();
}

PrimitiveCPtr OnnxLeakyReluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == kAttrAlpha) {
      prim->set_alpha(onnx_node_attr.f());
    }
  }

  prim->set_activation_type(mindspore::ActivationType::LEAKY_RELU);

  return prim->GetPrim();
}

PrimitiveCPtr OnnxPReluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::PReLUFusion>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);

  // PRelu has exactly 2 inputs: X and slope
  MS_CHECK_EQ(onnx_node.input_size(), C2NUM, nullptr);

  // Check if slope is provided as an initializer (constant tensor) in the ONNX graph
  const auto &input_name = onnx_node.input(1);
  auto node_iter = std::find_if(onnx_graph.initializer().begin(), onnx_graph.initializer().end(),
                                [input_name](const onnx::TensorProto &proto) { return proto.name() == input_name; });
  if (node_iter == onnx_graph.initializer().end()) {
    return prim->GetPrim();
  }

  const onnx::TensorProto &slope_data = *node_iter;
  std::vector<float> slope;
  int64_t slope_size;

  switch (slope_data.data_type()) {
    case onnx::TensorProto_DataType_FLOAT: {
      // check if slope data is stored in float_data
      if (slope_data.float_data_size() > 0) {
        slope_size = slope_data.float_data_size();
        MS_CHECK_TRUE_MSG(slope_size > 0, nullptr, "Invalid slope size for PRelu");
        slope.reserve(slope_size);
        for (int64_t i = 0; i < slope_size; i++) {
          slope.emplace_back(slope_data.float_data(i));
        }
        break;
      }

      const auto &raw = slope_data.raw_data();
      MS_CHECK_FALSE_MSG(raw.empty(), nullptr, "PRelu slope raw_data is empty");
      MS_CHECK_FALSE_MSG(raw.size() % sizeof(float) != 0, nullptr, "Invalid raw_data size for PRelu slope");

      slope_size = static_cast<int64_t>(raw.size() / sizeof(float));
      MS_CHECK_TRUE_MSG(slope_size > 0, nullptr, "Invalid slope size for PRelu");

      slope.resize(slope_size);
      MS_CHECK_TRUE_MSG(memcpy_s(slope.data(), raw.size(), raw.data(), raw.size()) == EOK, nullptr,
                        "memcpy_s failed for PRelu slope");
      break;
    }
    default: {
      MS_LOG(ERROR) << "Unsupported data type for slope in PRelu: " << slope_data.data_type();
      return nullptr;
    }
  }
  prim->set_slope(slope);
  // channel_shared is deprecated, remained for compatibility
  prim->set_channel_shared(slope_size == 1);
  return prim->GetPrim();
}

PrimitiveCPtr OnnxEluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::ELU);
  prim->set_alpha(1.0f);
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == kAttrAlpha) {
      prim->set_alpha(onnx_node_attr.f());
    }
  }

  return prim->GetPrim();
}

PrimitiveCPtr OnnxGeluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::GELU);
  bool approximate = false;
  // ONNX Gelu `approximate` is a string attribute: "none" (default, erf) or "tanh".
  // Map it onto the Activation primitive's approximate flag so the erf/tanh dispatch
  // downstream (fp32 runtime Gelu(), int8 LUT) honours the model's declared mode.
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "approximate") {
      approximate = onnx_node_attr.s() == "tanh";
    }
  }
  prim->set_approximate(approximate);
  return prim->GetPrim();
}

PrimitiveCPtr OnnxTanhParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::TANH);
  return prim->GetPrim();
}

PrimitiveCPtr OnnxSigmoidParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::SIGMOID);
  return prim->GetPrim();
}

PrimitiveCPtr OnnxHardSigmoidParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::HSIGMOID);
  bool has_alpha = false;
  bool has_beta = false;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == kAttrAlpha) {
      prim->set_alpha(onnx_node_attr.f());
      has_alpha = true;
    } else if (onnx_node_attr.name() == "beta") {
      prim->set_beta(onnx_node_attr.f());
      has_beta = true;
    }
  }
  if (!has_alpha) {
    prim->set_alpha(0.2f);
  }
  if (!has_beta) {
    prim->set_beta(0.5f);
  }
  return prim->GetPrim();
}

PrimitiveCPtr OnnxSoftPlusParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::SOFTPLUS);

  return prim->GetPrim();
}

PrimitiveCPtr OnnxSeluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::SeLU>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  return prim->GetPrim();
}

PrimitiveCPtr OnnxCeluParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(static_cast<mindspore::ActivationType>(schema::ActivationType_CELU));
  prim->set_alpha(1.0f);
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "alpha") {
      prim->set_alpha(onnx_node_attr.f());
    }
  }
  float celu_alpha = prim->get_alpha();
  MS_CHECK_TRUE_MSG(celu_alpha > 0.0f, nullptr, "Activation CELU alpha must be greater than 0.");
  return prim->GetPrim();
}

PrimitiveCPtr OnnxSwishParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Activation>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_activation_type(mindspore::ActivationType::SWISH);
  prim->set_alpha(1.0f);
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == kAttrAlpha) {
      prim->set_alpha(onnx_node_attr.f());
    }
  }
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxSwishParser("Swish", new OnnxSwishParser());
OnnxNodeRegistrar g_onnxReluParser("Relu", new OnnxReluParser());
OnnxNodeRegistrar g_onnxLeakyReluParser("LeakyRelu", new OnnxLeakyReluParser());
OnnxNodeRegistrar g_onnxPReluParser("PRelu", new OnnxPReluParser());
OnnxNodeRegistrar g_onnxEluParser("Elu", new OnnxEluParser());
OnnxNodeRegistrar g_onnxTanhParser("Tanh", new OnnxTanhParser());
OnnxNodeRegistrar g_onnxSigmoidParser("Sigmoid", new OnnxSigmoidParser());
OnnxNodeRegistrar g_onnxHardSigmoidParser("HardSigmoid", new OnnxHardSigmoidParser());
OnnxNodeRegistrar g_onnxSoftPlusParser("Softplus", new OnnxSoftPlusParser());
OnnxNodeRegistrar g_onnxGeluParser("Gelu", new OnnxGeluParser());
OnnxNodeRegistrar g_onnxMegatronGeluParser("GeLUFunction", new OnnxGeluParser());
OnnxNodeRegistrar g_onnxSeluParser("Selu", new OnnxSeluParser());
OnnxNodeRegistrar g_onnxCeluParser("Celu", new OnnxCeluParser());
}  // namespace lite
}  // namespace mindspore
