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

#include "tools/converter/parser/onnx/onnx_reduce_parser.h"
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include "src/common/ops/primitive/reduce_fusion.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
namespace {
bool GetTensorRankFromValueInfo(const onnx::ValueInfoProto &value_info, size_t *rank) {
  MS_CHECK_TRUE_RET(rank != nullptr, false);
  if (!value_info.has_type() || !value_info.type().has_tensor_type()) {
    return false;
  }
  const auto &shape = value_info.type().tensor_type().shape();
  *rank = static_cast<size_t>(shape.dim_size());
  return true;
}

template <typename ValueInfos>
bool GetTensorRankFromValueInfos(const ValueInfos &value_infos, const std::string &tensor_name, size_t *rank) {
  MS_CHECK_TRUE_RET(rank != nullptr, false);
  for (const auto &value_info : value_infos) {
    if (value_info.name() == tensor_name) {
      return GetTensorRankFromValueInfo(value_info, rank);
    }
  }
  return false;
}

bool GetTensorRankFromGraph(const onnx::GraphProto &onnx_graph, const std::string &tensor_name, size_t *rank) {
  MS_CHECK_TRUE_RET(rank != nullptr, false);
  if (GetTensorRankFromValueInfos(onnx_graph.input(), tensor_name, rank)) {
    return true;
  }
  if (GetTensorRankFromValueInfos(onnx_graph.value_info(), tensor_name, rank)) {
    return true;
  }
  if (GetTensorRankFromValueInfos(onnx_graph.output(), tensor_name, rank)) {
    return true;
  }

  for (const auto &initializer : onnx_graph.initializer()) {
    if (initializer.name() == tensor_name) {
      *rank = static_cast<size_t>(initializer.dims_size());
      return true;
    }
  }
  return false;
}

std::vector<int32_t> BuildAllAxes(size_t rank) {
  std::vector<int32_t> axes;
  axes.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    axes.push_back(static_cast<int32_t>(i));
  }
  return axes;
}
}  // namespace

PrimitiveCPtr OnnxReduceParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::ReduceFusion>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_keep_dims(true);
  auto prim_c = prim->GetPrim();
  MS_CHECK_TRUE_RET(prim_c != nullptr, nullptr);
  std::vector<int32_t> axes = {};
  bool has_axes = false;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "axes") {
      has_axes = true;
      const int &size = onnx_node_attr.ints_size();
      for (int i = 0; i < size; ++i) {
        axes.push_back(onnx_node_attr.ints(i));
      }
    } else if (attribute_name == "keepdims") {
      prim->set_keep_dims(static_cast<bool>(onnx_node_attr.i()));
    } else if (attribute_name == "noop_with_empty_axes") {
      MS_LOG(INFO) << "The noop_with_empty_axes attribute for reduction‑type operators in the latest ONNX release "
                      "controls behavior when axes is omitted or empty (default: false).";
      prim->set_skip_mode(static_cast<bool>(onnx_node_attr.i()));
    }
  }

  if (!has_axes && onnx_node.input_size() > 0) {
    size_t rank = 0;
    if (GetTensorRankFromGraph(onnx_graph, onnx_node.input(0), &rank) && rank > 0) {
      axes = BuildAllAxes(rank);
      has_axes = true;
    }
  }
  if (has_axes) {
    (void)prim_c->AddAttr("axes", MakeValue(axes));
  }

  const auto &type = onnx_node.op_type();
  if (type == "ReduceMean") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Mean);
  } else if (type == "ReduceMax") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Max);
  } else if (type == "ReduceMin") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Min);
  } else if (type == "ReduceSum") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Sum);
  } else if (type == "ReduceProd") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Prod);
  } else if (type == "ReduceSumSquare") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Sum_Square);
  } else if (type == "ReduceL2") {
    prim->set_mode(mindspore::ReduceMode::Reduce_L2);
  } else if (type == "ReduceL1") {
    prim->set_mode(mindspore::ReduceMode::Reduce_L1);
  } else if (type == "ReduceLogSum") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Log_Sum);
  } else if (type == "ReduceLogSumExp") {
    prim->set_mode(mindspore::ReduceMode::Reduce_Log_Sum_Exp);
  } else {
    MS_LOG(ERROR) << "unsupported reduce type: " << type;
    return nullptr;
  }

  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxReduceMeanParser("ReduceMean", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceMaxParser("ReduceMax", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceMinParser("ReduceMin", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceProdParser("ReduceProd", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceSumParser("ReduceSum", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceSumSquareParser("ReduceSumSquare", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceL2Parser("ReduceL2", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceL1Parser("ReduceL1", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceLogSumParser("ReduceLogSum", new OnnxReduceParser());
OnnxNodeRegistrar g_onnxReduceLogSumExpParser("ReduceLogSumExp", new OnnxReduceParser());
}  // namespace lite
}  // namespace mindspore
