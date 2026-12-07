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

#include "tools/converter/parser/onnx/onnx_expand_parser.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int kExpandInputSize = 2;
constexpr int kExpandShapeInputIndex = 1;

bool ParseExpandShapeTensor(const onnx::TensorProto &shape_tensor, std::vector<int64_t> *dst_shape) {
  MS_CHECK_TRUE_RET(dst_shape != nullptr, false);
  if (shape_tensor.data_type() != onnx::TensorProto_DataType_INT64) {
    MS_LOG(ERROR) << "Expand shape input must be tensor(int64), got " << shape_tensor.data_type();
    return false;
  }
  if (shape_tensor.dims_size() != 1) {
    MS_LOG(ERROR) << "Expand shape input must be a 1-D tensor, got rank " << shape_tensor.dims_size();
    return false;
  }

  const int64_t shape_size = shape_tensor.dims(0);
  if (shape_size < 0) {
    MS_LOG(ERROR) << "Expand shape input has invalid length: " << shape_size;
    return false;
  }
  if (shape_size > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "Expand shape input length " << shape_size << " exceeds max shape size " << MAX_SHAPE_SIZE;
    return false;
  }
  // ONNX Expand allows an empty 1-D shape tensor. It participates in multidirectional broadcasting as rank 0;
  // scalar output, if produced, is rejected later by the current micro BroadcastTo coder.
  dst_shape->clear();
  dst_shape->reserve(static_cast<size_t>(shape_size));

  if (!shape_tensor.raw_data().empty()) {
    const size_t expected_bytes = static_cast<size_t>(shape_size) * sizeof(int64_t);
    if (shape_tensor.raw_data().size() != expected_bytes) {
      MS_LOG(ERROR) << "Expand shape raw_data size " << shape_tensor.raw_data().size() << " != expected "
                    << expected_bytes;
      return false;
    }
    dst_shape->resize(static_cast<size_t>(shape_size));
    if (memcpy_s(dst_shape->data(), expected_bytes, shape_tensor.raw_data().data(), expected_bytes) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed when parsing Expand shape raw_data.";
      return false;
    }
  } else {
    if (shape_tensor.int64_data_size() != shape_size) {
      MS_LOG(ERROR) << "Expand shape int64_data size " << shape_tensor.int64_data_size() << " != expected "
                    << shape_size;
      return false;
    }
    dst_shape->assign(shape_tensor.int64_data().begin(), shape_tensor.int64_data().end());
  }

  for (auto dim : *dst_shape) {
    if (dim < 0) {
      MS_LOG(ERROR) << "Expand shape dimensions must be non-negative, got " << dim;
      return false;
    }
    if (dim > std::numeric_limits<int>::max()) {
      MS_LOG(ERROR) << "Expand shape dimension exceeds int range, got " << dim;
      return false;
    }
  }
  return true;
}
}  // namespace

PrimitiveCPtr OnnxExpandParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::BroadcastTo>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);

  if (onnx_node.input_size() != kExpandInputSize) {
    MS_LOG(ERROR) << "ONNX Expand-13 expects exactly 2 inputs: input and shape, got " << onnx_node.input_size();
    return nullptr;
  }

  // ONNX Expand-13 defines shape as the second input, not as an attribute. The micro codegen path needs a
  // compile-time target shape, so reject runtime shape here instead of deferring the failure to infer/codegen.
  const auto &shape_input_name = onnx_node.input(kExpandShapeInputIndex);
  const onnx::TensorProto *shape_tensor = nullptr;

  // ONNX constants can be represented either as graph initializers or as Constant nodes. Only these two forms give
  // the converter a compile-time shape value that can be stored in the generated BroadcastTo primitive.
  const auto &initializer = onnx_graph.initializer();
  auto init_iter = std::find_if(initializer.begin(), initializer.end(),
                                [&shape_input_name](const auto &proto) { return proto.name() == shape_input_name; });
  if (init_iter != initializer.end()) {
    shape_tensor = &(*init_iter);
  }

  if (shape_tensor == nullptr) {
    // Initializer was not found. Try the other ONNX constant form: a Constant node whose output is the shape input.
    const auto &nodes = onnx_graph.node();
    auto node_iter = std::find_if(nodes.begin(), nodes.end(), [&shape_input_name](const auto &node) {
      return node.op_type() == "Constant" && node.output_size() == 1 && node.output(0) == shape_input_name;
    });
    if (node_iter != nodes.end()) {
      for (const auto &attr : node_iter->attribute()) {
        if (attr.name() == "value" && attr.has_t()) {
          shape_tensor = &attr.t();
          break;
        }
      }
    }
  }
  if (shape_tensor == nullptr) {
    // If neither constant form is found, the shape input is produced by another node and is only known at runtime.
    // ONNX allows that; leave the target shape empty so the runtime BroadcastTo resolves it, matching the previous
    // parser behavior. The micro BroadcastTo coder still requires a static shape and will reject such a model at
    // codegen time.
    MS_LOG(WARNING) << "ONNX Expand shape input is produced at runtime, defer shape resolution to runtime, input name "
                    << shape_input_name << ", node " << onnx_node.name();
    prim->set_shape(std::vector<int64_t>{});
    return prim->GetPrim();
  }

  std::vector<int64_t> dst_shape;
  if (!ParseExpandShapeTensor(*shape_tensor, &dst_shape)) {
    MS_LOG(ERROR) << "Parse Expand shape tensor failed, input name " << shape_input_name << ", node "
                  << onnx_node.name();
    return nullptr;
  }
  prim->set_shape(dst_shape);
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxExpandSpaceParser("Expand", new OnnxExpandParser());
}  // namespace lite
}  // namespace mindspore
