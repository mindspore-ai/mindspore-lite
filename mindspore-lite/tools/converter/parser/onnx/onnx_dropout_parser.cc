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

#include "tools/converter/parser/onnx/onnx_dropout_parser.h"
#include <memory>
#include "infer/ops_func_impl/dropout.h"
#include "op_def/auto_generate/gen_lite_ops.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int kDropoutInputIndex = 0;
constexpr int kDropoutRatioIndex = 1;
constexpr int kDropoutTrainingModeIndex = 2;
constexpr int kDropoutOutputIndex = 0;
constexpr int kDropoutMaxInputSize = 3;
constexpr int kDropoutMaxOutputSize = 2;
constexpr int kOnnxBoolRawDataSize = 1;

bool IsOptionalInputEmpty(const onnx::NodeProto &onnx_node, int index) {
  return onnx_node.input_size() <= index || onnx_node.input(index).empty();
}

bool GetScalarBoolFromTensor(const onnx::TensorProto &tensor, bool *value) {
  MS_CHECK_TRUE_RET(value != nullptr, false);
  bool overflow = false;
  auto data_count = OnnxNodeParser::GetOnnxElementNum(tensor, &overflow);
  if (overflow || data_count != 1) {
    MS_LOG(ERROR) << "Dropout training_mode must be a scalar bool tensor.";
    return false;
  }
  if (tensor.data_type() != onnx::TensorProto_DataType_BOOL) {
    MS_LOG(ERROR) << "Dropout training_mode must be bool, got " << tensor.data_type();
    return false;
  }
  if (!tensor.raw_data().empty()) {
    if (tensor.raw_data().size() != kOnnxBoolRawDataSize) {
      MS_LOG(ERROR) << "Dropout training_mode raw_data size is invalid.";
      return false;
    }
    *value = (tensor.raw_data()[0] != 0);
    return true;
  }
  if (tensor.int32_data_size() == 1) {
    *value = tensor.int32_data(0) != 0;
    return true;
  }
  MS_LOG(ERROR) << "Dropout training_mode tensor data is empty.";
  return false;
}
}  // namespace

PrimitiveCPtr OnnxDropoutParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  MS_CHECK_GE(onnx_node.input_size(), C1NUM, nullptr);
  MS_CHECK_LE(onnx_node.input_size(), kDropoutMaxInputSize, nullptr);
  MS_CHECK_GE(onnx_node.output_size(), C1NUM, nullptr);
  MS_CHECK_LE(onnx_node.output_size(), kDropoutMaxOutputSize, nullptr);
  MS_CHECK_FALSE_MSG(onnx_node.input(kDropoutInputIndex).empty(), nullptr, "Dropout data input is empty.");
  MS_CHECK_FALSE_MSG(onnx_node.output(kDropoutOutputIndex).empty(), nullptr, "Dropout output is empty.");

  if (!IsOptionalInputEmpty(onnx_node, kDropoutTrainingModeIndex)) {
    auto training_mode = OnnxNodeParser::GetConstantTensorData(onnx_graph, onnx_node.input(kDropoutTrainingModeIndex));
    if (training_mode == nullptr) {
      MS_LOG(ERROR) << "Dropout training_mode must be a constant false tensor for inference conversion.";
      return nullptr;
    }
    bool is_training = false;
    if (!GetScalarBoolFromTensor(*training_mode, &is_training)) {
      return nullptr;
    }
    if (is_training) {
      MS_LOG(ERROR) << "Dropout training_mode=true is not supported in inference conversion.";
      return nullptr;
    }
  }

  auto prim = std::make_unique<ops::Dropout>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  if (!IsOptionalInputEmpty(onnx_node, kDropoutRatioIndex)) {
    MS_LOG(INFO) << "Dropout ratio input is ignored during inference conversion.";
  }

  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxDropoutParser("Dropout", new OnnxDropoutParser());
}  // namespace lite
}  // namespace mindspore
