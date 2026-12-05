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

#include "tools/converter/parser/onnx/onnx_qlinear_conv_adjust.h"
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "nnacl_c/op_base.h"
#include "ops_utils/op_utils.h"
#include "tools/common/tensor_util.h"
#include "tools/converter/parser/onnx/onnx_qlinear_conv_parser.h"
#include "tools/converter/quantizer/quant_param_holder.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore::lite {
namespace {
constexpr size_t kQLinearConvNodeSizeWithoutBias = 9;
constexpr size_t kQLinearConvNodeSizeWithBias = 10;
constexpr size_t kQLinearXIndex = 1;
constexpr size_t kQLinearXScaleIndex = 2;
constexpr size_t kQLinearXZeroPointIndex = 3;
constexpr size_t kQLinearWIndex = 4;
constexpr size_t kQLinearWScaleIndex = 5;
constexpr size_t kQLinearWZeroPointIndex = 6;
constexpr size_t kQLinearYScaleIndex = 7;
constexpr size_t kQLinearYZeroPointIndex = 8;
constexpr size_t kQLinearBiasIndex = 9;

tensor::TensorPtr GetConstTensor(const AnfNodePtr &node) {
  if (node == nullptr || !node->isa<Parameter>()) {
    return nullptr;
  }
  auto parameter = node->cast<ParameterPtr>();
  if (parameter == nullptr || !parameter->has_default()) {
    return nullptr;
  }
  return parameter->default_param()->cast<tensor::TensorPtr>();
}

bool GetQuantParams(const CNodePtr &cnode, size_t scale_index, size_t zero_point_index, bool per_channel,
                    std::vector<schema::QuantParamT> *quant_params) {
  MS_CHECK_TRUE_RET(cnode != nullptr && quant_params != nullptr, false);
  auto scale_tensor = GetConstTensor(cnode->input(scale_index));
  auto zero_point_tensor = GetConstTensor(cnode->input(zero_point_index));
  if (scale_tensor == nullptr || zero_point_tensor == nullptr || scale_tensor->data_c() == nullptr ||
      zero_point_tensor->data_c() == nullptr) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " requires constant QLinearConv scale and zero point.";
    return false;
  }
  if (scale_tensor->data_type() != kNumberTypeFloat32 || zero_point_tensor->data_type() != kNumberTypeInt8) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " only supports float32 scale and int8 zero point.";
    return false;
  }
  auto quant_count = scale_tensor->ElementsNum();
  if (quant_count <= 0 || zero_point_tensor->ElementsNum() != quant_count || (!per_channel && quant_count != 1)) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " has invalid QLinearConv quantization parameter shapes.";
    return false;
  }

  auto scales = static_cast<const float *>(scale_tensor->data_c());
  auto zero_points = static_cast<const int8_t *>(zero_point_tensor->data_c());
  quant_params->reserve(static_cast<size_t>(quant_count));
  for (int64_t i = 0; i < quant_count; ++i) {
    if (!std::isfinite(scales[i]) || scales[i] <= 0.0f) {
      MS_LOG(ERROR) << cnode->fullname_with_scope() << " QLinearConv scale must be finite and positive.";
      return false;
    }
    schema::QuantParamT quant_param;
    quant_param.scale = scales[i];
    quant_param.zeroPoint = static_cast<int>(zero_points[i]);
    quant_param.numBits = C8NUM;
    quant_param.inited = true;
    if (scale_index == kQLinearYScaleIndex) {
      quant_param.roundType = Rounding_ToNearestEven;
    }
    quant_params->emplace_back(quant_param);
  }
  return true;
}

std::vector<schema::QuantParamT> MakeBiasQuantParams(const std::vector<schema::QuantParamT> &input_quant_params,
                                                     const std::vector<schema::QuantParamT> &weight_quant_params) {
  std::vector<schema::QuantParamT> bias_quant_params;
  bias_quant_params.reserve(weight_quant_params.size());
  for (const auto &weight_quant_param : weight_quant_params) {
    schema::QuantParamT bias_quant_param;
    bias_quant_param.scale = input_quant_params.front().scale * weight_quant_param.scale;
    bias_quant_param.zeroPoint = 0;
    bias_quant_param.numBits = C32NUM;
    bias_quant_param.inited = true;
    bias_quant_params.emplace_back(bias_quant_param);
  }
  return bias_quant_params;
}

ParameterPtr CreateZeroBias(const FuncGraphPtr &func_graph, const CNodePtr &cnode, int64_t output_channel) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr && output_channel > 0, nullptr);
  std::vector<int32_t> bias_data(static_cast<size_t>(output_channel), 0);
  auto bias_tensor =
    CreateTensorInfo(bias_data.data(), bias_data.size() * sizeof(int32_t), {output_channel}, kNumberTypeInt32);
  MS_CHECK_TRUE_RET(bias_tensor != nullptr, nullptr);
  return opt::BuildParameterNode(func_graph, bias_tensor, cnode->fullname_with_scope() + "_zero_bias");
}

bool LowerQLinearConv(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr, false);
  if (cnode->size() != kQLinearConvNodeSizeWithoutBias && cnode->size() != kQLinearConvNodeSizeWithBias) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " requires 8 or 9 QLinearConv inputs.";
    return false;
  }

  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_CHECK_TRUE_RET(primitive != nullptr, false);
  auto group_attr = primitive->GetAttr(ops::kGroup);
  if (group_attr == nullptr || GetValue<int64_t>(group_attr) != 1) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " only supports group=1 QLinearConv for Micro.";
    return false;
  }

  auto weight_tensor = GetConstTensor(cnode->input(kQLinearWIndex));
  if (weight_tensor == nullptr || weight_tensor->data_c() == nullptr || weight_tensor->shape().size() != C4NUM ||
      weight_tensor->shape().front() <= 0) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " requires a constant 4-D QLinearConv weight.";
    return false;
  }
  const int64_t output_channel = weight_tensor->shape().front();

  // ONNX defaults omitted strides to one along each spatial axis. Unlike
  // dilation, padding and group, the shared Conv parser leaves stride unset.
  if (primitive->GetAttr(ops::kStride) == nullptr) {
    primitive->AddAttr(ops::kStride, MakeValue(std::vector<int64_t>{1, 1}));
  }

  std::vector<schema::QuantParamT> input_quant_params;
  std::vector<schema::QuantParamT> weight_quant_params;
  std::vector<schema::QuantParamT> output_quant_params;
  if (!GetQuantParams(cnode, kQLinearXScaleIndex, kQLinearXZeroPointIndex, false, &input_quant_params) ||
      !GetQuantParams(cnode, kQLinearWScaleIndex, kQLinearWZeroPointIndex, true, &weight_quant_params) ||
      !GetQuantParams(cnode, kQLinearYScaleIndex, kQLinearYZeroPointIndex, false, &output_quant_params)) {
    return false;
  }
  for (auto &input_quant_param : input_quant_params) {
    input_quant_param.multiplier = 1;
  }
  if (weight_quant_params.size() > 1 && static_cast<int64_t>(weight_quant_params.size()) != output_channel) {
    MS_LOG(ERROR) << cnode->fullname_with_scope()
                  << " requires per-channel weight quantization parameters to match the output channel count.";
    return false;
  }

  TypeId input_type = kTypeUnknown;
  TypeId weight_type = kTypeUnknown;
  if (opt::GetDataTypeFromAnfNode(cnode->input(kQLinearXIndex), &input_type) != RET_OK ||
      opt::GetDataTypeFromAnfNode(cnode->input(kQLinearWIndex), &weight_type) != RET_OK) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " failed to get QLinearConv input tensor data types.";
    return false;
  }
  if (input_type != kNumberTypeInt8 || weight_type != kNumberTypeInt8) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " only supports int8 QLinearConv lowering to Conv2DFusion.";
    return false;
  }

  AnfNodePtr bias_node;
  if (cnode->size() == kQLinearConvNodeSizeWithBias) {
    auto bias_tensor = GetConstTensor(cnode->input(kQLinearBiasIndex));
    if (bias_tensor == nullptr || bias_tensor->data_c() == nullptr || bias_tensor->data_type() != kNumberTypeInt32 ||
        bias_tensor->shape().size() != 1 || bias_tensor->ElementsNum() != output_channel) {
      MS_LOG(ERROR) << cnode->fullname_with_scope() << " requires int32 bias with one value per output channel.";
      return false;
    }
    bias_node = cnode->input(kQLinearBiasIndex);
  } else {
    bias_node = CreateZeroBias(func_graph, cnode, output_channel);
    MS_CHECK_TRUE_RET(bias_node != nullptr, false);
  }

  auto bias_quant_params = MakeBiasQuantParams(input_quant_params, weight_quant_params);
  auto quant_param_holder = std::make_shared<QuantParamHolder>(3, 1);
  MS_CHECK_TRUE_RET(quant_param_holder != nullptr, false);
  quant_param_holder->set_input_quant_param(0, input_quant_params);
  quant_param_holder->set_input_quant_param(1, weight_quant_params);
  quant_param_holder->set_input_quant_param(C2NUM, bias_quant_params);
  quant_param_holder->set_output_quant_param(0, output_quant_params);
  quant_param_holder->set_quant_type(quant::QUANT_ALL);
  primitive->AddAttr("quant_params", quant_param_holder);
  primitive->EraseAttr(kOnnxQLinearConv);

  auto output_shape = opt::GetAnfNodeOutputShape(cnode, 0);
  auto output_abstract = CreateTensorAbstract(output_shape, kNumberTypeInt8);
  MS_CHECK_TRUE_RET(output_abstract != nullptr, false);
  cnode->set_abstract(output_abstract);
  cnode->set_inputs({cnode->input(0), cnode->input(kQLinearXIndex), cnode->input(kQLinearWIndex), bias_node});
  return true;
}
}  // namespace

bool OnnxQLinearConvAdjust::HasOp(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  for (const auto &cnode : func_graph->GetOrderedCnodes()) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive != nullptr && primitive->GetAttr(kOnnxQLinearConv) != nullptr) {
      return true;
    }
  }
  return false;
}

bool OnnxQLinearConvAdjust::Adjust(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  bool changed = false;
  for (auto &cnode : func_graph->GetOrderedCnodes()) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive == nullptr || primitive->GetAttr(kOnnxQLinearConv) == nullptr) {
      continue;
    }
    if (!LowerQLinearConv(func_graph, cnode)) {
      return false;
    }
    changed = true;
  }
  if (changed) {
    opt::UpdateManager(func_graph);
  }
  return true;
}
}  // namespace mindspore::lite
