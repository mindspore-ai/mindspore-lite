/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/onnx/onnx_scatter_elements_parser.h"
#include <algorithm>
#include <memory>
#include <string>
#include "ir/dtype.h"
#include "infer/scatter_elements.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int32_t kScatterElementsInputNum = 3;
constexpr int32_t kDataInputIndex = 0;
constexpr int32_t kUpdateInputIndex = 2;

TypeId QueryElementType(const onnx::GraphProto &onnx_graph, const std::string &tensor_name) {
  auto type_from_type_proto = [](const onnx::TypeProto &type) {
    if (type.value_case() != onnx::TypeProto::kTensorType) {
      return kTypeUnknown;
    }
    auto onnx_type = type.tensor_type().elem_type();
    if (onnx_type == onnx::TensorProto_DataType_UNDEFINED) {
      return kTypeUnknown;
    }
    return OnnxNodeParser::GetDataTypeFromOnnx(static_cast<onnx::TensorProto_DataType>(onnx_type));
  };
  auto input_iter =
    std::find_if(onnx_graph.input().begin(), onnx_graph.input().end(),
                 [&tensor_name](const onnx::ValueInfoProto &input) { return input.name() == tensor_name; });
  if (input_iter != onnx_graph.input().end()) {
    auto type = type_from_type_proto(input_iter->type());
    if (type != kTypeUnknown) {
      return type;
    }
  }
  auto value_info_iter =
    std::find_if(onnx_graph.value_info().begin(), onnx_graph.value_info().end(),
                 [&tensor_name](const onnx::ValueInfoProto &value_info) { return value_info.name() == tensor_name; });
  if (value_info_iter != onnx_graph.value_info().end()) {
    auto type = type_from_type_proto(value_info_iter->type());
    if (type != kTypeUnknown) {
      return type;
    }
  }
  auto initializer_iter =
    std::find_if(onnx_graph.initializer().begin(), onnx_graph.initializer().end(),
                 [&tensor_name](const onnx::TensorProto &initializer) { return initializer.name() == tensor_name; });
  if (initializer_iter != onnx_graph.initializer().end()) {
    if (initializer_iter->data_type() == onnx::TensorProto_DataType_UNDEFINED) {
      return kTypeUnknown;
    }
    return OnnxNodeParser::GetDataTypeFromOnnx(static_cast<onnx::TensorProto_DataType>(initializer_iter->data_type()));
  }
  return kTypeUnknown;
}

bool IsSupportedElementType(TypeId type) { return type == kNumberTypeFloat32 || type == kNumberTypeInt32; }

bool CheckSupportedElementType(TypeId type, const std::string &tensor_name) {
  if (type == kTypeUnknown || IsSupportedElementType(type)) {
    return true;
  }
  MS_LOG(ERROR) << "ScatterElements does not support the data type " << TypeIdToString(type) << " of input '"
                << tensor_name << "'.";
  return false;
}
}  // namespace

PrimitiveCPtr OnnxScatterElementsParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  if (onnx_node.input_size() < kScatterElementsInputNum) {
    MS_LOG(ERROR) << "ScatterElements should have at least " << kScatterElementsInputNum
                  << " inputs, but got: " << onnx_node.input_size();
    return nullptr;
  }
  auto prim = std::make_unique<ops::ScatterElements>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_axis(0);
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "axis") {
      prim->set_axis(onnx_node_attr.i());
    } else if (attribute_name == "reduction" && onnx_node_attr.s() != "none") {
      MS_LOG(ERROR) << "Unsupported reduction: " << onnx_node_attr.s().c_str()
                    << ", ScatterElements only supports reduction=none.";
      return nullptr;
    }
  }

  const auto &data_name = onnx_node.input(kDataInputIndex);
  const auto &update_name = onnx_node.input(kUpdateInputIndex);
  auto data_type = QueryElementType(onnx_graph, data_name);
  auto update_type = QueryElementType(onnx_graph, update_name);
  if (!CheckSupportedElementType(data_type, data_name) || !CheckSupportedElementType(update_type, update_name)) {
    return nullptr;
  }
  if (data_type != kTypeUnknown && update_type != kTypeUnknown && data_type != update_type) {
    MS_LOG(ERROR) << "ScatterElements data and updates should have the same data type, but '" << data_name
                  << "' got: " << TypeIdToString(data_type) << " and '" << update_name
                  << "' got: " << TypeIdToString(update_type) << ".";
    return nullptr;
  }
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxScatterElementsParser("ScatterElements", new OnnxScatterElementsParser());
}  // namespace lite
}  // namespace mindspore
