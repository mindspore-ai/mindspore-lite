/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/onnx/onnx_unsqueeze_parser.h"
#include <memory>
#include <vector>
#include "infer/unsqueeze.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int kUnsqueezeMaxInputSize = 2;

bool ParseUnsqueezeAxes(const onnx::TensorProto &axes_proto, const onnx::NodeProto &onnx_node,
                        std::vector<int64_t> *axes) {
  MS_CHECK_TRUE_RET(axes != nullptr, false);
  if (axes_proto.dims_size() != 1) {
    MS_LOG(ERROR) << "Unsqueeze axes input must be a 1-D tensor, current node " << onnx_node.name();
    return false;
  }
  auto axes_tensor = OnnxNodeParser::CopyOnnxTensorData(axes_proto);
  if (axes_tensor == nullptr || axes_tensor->data_type() != kNumberTypeInt64) {
    MS_LOG(ERROR) << "Unsqueeze axes input must be tensor(int64), current node " << onnx_node.name();
    return false;
  }
  const auto axis_count = axes_tensor->ElementsNum();
  axes->clear();
  if (axis_count == 0) {
    return true;
  }
  const auto *axis_data = static_cast<const int64_t *>(axes_tensor->data_c());
  MS_CHECK_TRUE_RET(axis_data != nullptr, false);
  axes->assign(axis_data, axis_data + axis_count);
  return true;
}
}  // namespace

PrimitiveCPtr OnnxUnSqueezeParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Unsqueeze>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  if (onnx_node.input_size() > kUnsqueezeMaxInputSize) {
    MS_LOG(ERROR) << "Unsqueeze supports at most two inputs, but got " << onnx_node.input_size() << ", current node "
                  << onnx_node.name();
    return nullptr;
  }

  std::vector<int64_t> axis;
  const bool has_axis_input =
    onnx_node.input_size() == kUnsqueezeMaxInputSize && !onnx_node.input(kUnsqueezeMaxInputSize - 1).empty();
  if (!has_axis_input) {
    for (const auto &onnx_node_attr : onnx_node.attribute()) {
      const auto &attribute_name = onnx_node_attr.name();
      if (attribute_name == "axes") {
        axis.assign(onnx_node_attr.ints().begin(), onnx_node_attr.ints().end());
      }
    }
  } else {
    const auto &input_name = onnx_node.input(1);
    auto axis_tensor = OnnxNodeParser::GetConstantTensorData(onnx_graph, input_name);
    if (axis_tensor == nullptr) {
      MS_LOG(ERROR) << "Failed to find const axis input, input name " << input_name << ", current node "
                    << onnx_node.name();
      return nullptr;
    }
    if (!ParseUnsqueezeAxes(*axis_tensor, onnx_node, &axis)) {
      return nullptr;
    }
  }
  if (axis.empty()) {
    MS_LOG(ERROR) << "Unsqueeze requires at least one axis, current node " << onnx_node.name();
    return nullptr;
  }
  prim->set_axis(axis);

  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxUnsqueezeParser("Unsqueeze", new OnnxUnSqueezeParser());
}  // namespace lite
}  // namespace mindspore
