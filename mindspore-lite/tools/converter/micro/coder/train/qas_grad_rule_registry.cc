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

#include "tools/converter/micro/coder/train/qas_grad_rule_registry.h"

#include <cstdint>
#include <utility>

#include "include/errorcode.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kDivInputCount = 2;
constexpr size_t kDataInputIndex = 0;
constexpr size_t kIndicesInputIndex = 1;
constexpr size_t kWeightInputIndex = 1;
constexpr size_t kBiasInputIndex = 2;
constexpr size_t kMinimumLinearInputCount = 2;
constexpr size_t kLinearInputCountWithBias = 3;
constexpr size_t kConvInputCount = 3;
constexpr size_t kConv3DMinInputCount = 2;
constexpr size_t kConv3DMaxInputCount = 3;
constexpr size_t kAddInputCount = 2;
constexpr size_t kSingleOutputCount = 1;
constexpr size_t kReduceInputCount = 2;
constexpr size_t kPowInputCount = 2;

class QasIndexedGradRule final : public GradRule {
 public:
  QasIndexedGradRule(std::vector<size_t> differentiable, std::vector<size_t> retained)
      : differentiable_(std::move(differentiable)), retained_(std::move(retained)) {}
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "QAS indexed node or result is nullptr.");
    result->differentiable_input_indices = differentiable_;
    result->trainable_input_indices.clear();
    result->retained_input_indices = retained_;
    result->retained_output_indices.clear();
    return RET_OK;
  }

 private:
  std::vector<size_t> differentiable_;
  std::vector<size_t> retained_;
};

class QasLinearGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "QAS linear node, training graph, or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() >= kMinimumLinearInputCount && node.inputs.size() <= kLinearInputCountWithBias &&
          node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS linear node requires data, weight, optional bias and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &forward_tensors = context.training_graph->forward_tensors;
    if (!(node.inputs.at(kDataInputIndex) < forward_tensors.size() &&
          node.inputs.at(kWeightInputIndex) < forward_tensors.size())) {
      MS_LOG(ERROR) << "QAS linear input tensor id is out of range: node=" << node.name;
      return RET_ERROR;
    }
    if (!(!forward_tensors.at(node.inputs.at(kDataInputIndex)).is_const &&
          forward_tensors.at(node.inputs.at(kWeightInputIndex)).is_const)) {
      MS_LOG(ERROR) << "QAS linear backward currently supports only data input 0 and "
                       "const weight input 1: node="
                    << node.name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {kDataInputIndex};
    result->trainable_input_indices = {kWeightInputIndex};
    if (node.inputs.size() == kLinearInputCountWithBias) {
      if (!(node.inputs.at(kBiasInputIndex) < forward_tensors.size())) {
        MS_LOG(ERROR) << "QAS linear bias tensor id is out of range: node=" << node.name;
        return RET_ERROR;
      }
      if (!(forward_tensors.at(node.inputs.at(kBiasInputIndex)).is_const)) {
        MS_LOG(ERROR) << "QAS linear backward currently requires const bias input 2: node=" << node.name;
        return RET_NOT_SUPPORT;
      }
      result->trainable_input_indices.emplace_back(kBiasInputIndex);
    }
    result->retained_input_indices = {kDataInputIndex, kWeightInputIndex};
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasConvGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "QAS Conv2D node or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() == kConvInputCount && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Conv2D requires input, weight, bias and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {kDataInputIndex};
    result->trainable_input_indices = {kWeightInputIndex, kBiasInputIndex};
    result->retained_input_indices = {kDataInputIndex, kWeightInputIndex};
    result->retained_output_indices = {kDataInputIndex};
    return RET_OK;
  }
};

class QasConv3DGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "QAS Conv3D node or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() >= kConv3DMinInputCount && node.inputs.size() <= kConv3DMaxInputCount &&
          node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Conv3D requires data, weight, an optional bias and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {kDataInputIndex};
    result->trainable_input_indices = {kWeightInputIndex};
    result->retained_input_indices = {kDataInputIndex, kWeightInputIndex};
    result->retained_output_indices.clear();
    if (node.inputs.size() == kConv3DMaxInputCount) {
      result->trainable_input_indices.emplace_back(kBiasInputIndex);
    }
    return RET_OK;
  }
};

class QasReduceGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "QAS Reduce forward node or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() == kReduceInputCount && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Reduce requires data, axes and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {0};
    result->trainable_input_indices.clear();
    result->retained_input_indices.clear();
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasResizeGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "QAS Resize forward node or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(!node.inputs.empty() && node.outputs.size() == 1)) {
      MS_LOG(ERROR) << "QAS Resize requires a data input and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {0};
    result->trainable_input_indices.clear();
    result->retained_input_indices.clear();
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasPowGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "QAS Pow forward node, graph, or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() == kPowInputCount && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Pow requires two inputs and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &tensors = context.training_graph->forward_tensors;
    if (!(node.inputs[0] < tensors.size() && node.inputs[1] < tensors.size())) {
      MS_LOG(ERROR) << "QAS Pow input tensor id is out of range: " << node.name;
      return RET_ERROR;
    }
    result->differentiable_input_indices = {0};
    if (!tensors.at(node.inputs[1]).is_const) {
      result->differentiable_input_indices.emplace_back(1);
    }
    result->trainable_input_indices.clear();
    result->retained_input_indices = {0, 1};
    result->retained_output_indices = {0};
    return RET_OK;
  }
};

class QasAddGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.forward_node->op_coder != nullptr &&
                        context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "QAS Add node, coder, training graph, or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() == kAddInputCount && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Add requires two inputs and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &tensors = context.training_graph->forward_tensors;
    result->differentiable_input_indices.clear();
    result->trainable_input_indices.clear();
    int64_t elements = -1;
    std::vector<int> reference_shape;
    for (size_t input_index = 0; input_index < kAddInputCount; ++input_index) {
      const auto tensor_id = node.inputs.at(input_index);
      if (!(tensor_id < tensors.size() && tensors.at(tensor_id).tensor != nullptr)) {
        MS_LOG(ERROR) << "QAS Add input tensor id is invalid: node=" << node.name;
        return RET_ERROR;
      }
      const auto &forward_tensor = tensors.at(tensor_id);
      if (!(forward_tensor.tensor->data_type() == kNumberTypeInt8 &&
            forward_tensor.tensor->quant_params().size() == 1)) {
        MS_LOG(ERROR) << "QAS Add requires INT8 inputs with quantization parameters: " << node.name;
        return RET_NOT_SUPPORT;
      }
      if (!(forward_tensor.tensor->ElementsNum() > 0)) {
        MS_LOG(ERROR) << "QAS Add requires static non-empty inputs: " << node.name;
        return RET_NOT_SUPPORT;
      }
      if (elements < 0) {
        elements = forward_tensor.tensor->ElementsNum();
        reference_shape = forward_tensor.tensor->shape();
      } else {
        if (!(forward_tensor.tensor->ElementsNum() == elements && forward_tensor.tensor->shape() == reference_shape)) {
          MS_LOG(ERROR) << "QAS Add backward does not support broadcast: " << node.name;
          return RET_NOT_SUPPORT;
        }
      }
      if (forward_tensor.is_const) {
        result->trainable_input_indices.emplace_back(input_index);
      } else {
        result->differentiable_input_indices.emplace_back(input_index);
      }
    }
    MS_CHECK_TRUE_MSG(node.outputs.front() < tensors.size() && tensors.at(node.outputs.front()).tensor != nullptr,
                      RET_ERROR, "QAS Add output tensor id is invalid: node=" << node.name);
    const auto &output_tensor = tensors.at(node.outputs.front());
    if (!(output_tensor.tensor->data_type() == kNumberTypeInt8 && output_tensor.tensor->quant_params().size() == 1 &&
          output_tensor.tensor->ElementsNum() == elements)) {
      MS_LOG(ERROR) << "QAS Add requires an INT8 same-shape output with quantization parameters: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto *parameter = reinterpret_cast<const ArithmeticParameter *>(node.op_coder->get_parameter());
    MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Add parameter is nullptr: " << node.name);
    if (!(parameter->activation_type_ == ActType_No)) {
      MS_LOG(ERROR) << "QAS Add backward does not support fused activation: " << node.name;
      return RET_NOT_SUPPORT;
    }
    result->retained_input_indices.clear();
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasDequantGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "QAS dequant node or result is nullptr.");
    if (!(!context.forward_node->inputs.empty() && context.forward_node->outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS dequant node requires a data input and one output.";
      return RET_NOT_SUPPORT;
    }
    MS_CHECK_TRUE_MSG(context.training_graph != nullptr, RET_NULL_PTR, "QAS cast training graph is nullptr.");
    const auto &node = *context.forward_node;
    const auto *input = context.training_graph->forward_tensors.at(node.inputs.front()).tensor;
    const auto *output = context.training_graph->forward_tensors.at(node.outputs.front()).tensor;
    MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "QAS cast tensor is nullptr.");
    if (input->data_type() == kNumberTypeInt8 && output->data_type() == kNumberTypeFloat32) {
      result->differentiable_input_indices = {kDataInputIndex};
    } else if (input->data_type() == kNumberTypeFloat32 && output->data_type() == kNumberTypeInt8) {
      // The model input quantizer is a deliberate gradient boundary. No
      // trainable parameter exists before it.
      result->differentiable_input_indices.clear();
    } else {
      MS_LOG(ERROR) << "unsupported QAS QuantDTypeCast boundary: node=" << node.name
                    << ", input_type=" << input->data_type() << ", output_type=" << output->data_type();
      return RET_NOT_SUPPORT;
    }
    result->trainable_input_indices.clear();
    result->retained_input_indices.clear();
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasConcatGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "QAS Concat forward node, training graph, or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(!node.inputs.empty() && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Concat requires at least one input and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &forward_tensors = context.training_graph->forward_tensors;
    // Concat has no weight parameters; every non-const data input receives an
    // activation gradient (variable input count, so a dedicated rule is needed
    // instead of the fixed-index QasIndexedGradRule). Backward needs only shape
    // and axis metadata: no forward value is retained.
    for (size_t index = 0; index < node.inputs.size(); ++index) {
      if (!(node.inputs.at(index) < forward_tensors.size())) {
        MS_LOG(ERROR) << "QAS Concat input tensor id is out of range: node=" << node.name << ", index=" << index;
        return RET_ERROR;
      }
      if (!forward_tensors.at(node.inputs.at(index)).is_const) {
        result->differentiable_input_indices.emplace_back(index);
      }
    }
    result->trainable_input_indices.clear();
    result->retained_input_indices.clear();
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasDivGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "QAS Div forward node, graph, or result is nullptr.");
    const auto &node = *context.forward_node;
    result->differentiable_input_indices.clear();
    result->trainable_input_indices.clear();
    if (!(node.inputs.size() == kDivInputCount && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS Div requires two inputs and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &tensors = context.training_graph->forward_tensors;
    for (size_t index = 0; index < kDivInputCount; ++index) {
      if (!(node.inputs[index] < tensors.size())) {
        MS_LOG(ERROR) << "QAS Div input tensor id is out of range: " << node.name;
        return RET_ERROR;
      }
      if (tensors.at(node.inputs[index]).is_const) {
        result->trainable_input_indices.emplace_back(index);
      } else {
        result->differentiable_input_indices.emplace_back(index);
      }
    }
    result->retained_input_indices = {0, 1};
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class QasInstanceNormGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "QAS InstanceNorm node, graph or result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() == kConvInputCount && node.outputs.size() == kSingleOutputCount)) {
      MS_LOG(ERROR) << "QAS InstanceNorm requires x, gamma, beta and one output: " << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &tensors = context.training_graph->forward_tensors;
    for (size_t index = 0; index < kConvInputCount; ++index) {
      if (!(node.inputs.at(index) < tensors.size())) {
        MS_LOG(ERROR) << "QAS InstanceNorm input tensor id is out of range: " << node.name;
        return RET_ERROR;
      }
    }
    if (!(!tensors.at(node.inputs.at(kDataInputIndex)).is_const &&
          tensors.at(node.inputs.at(kWeightInputIndex)).is_const &&
          tensors.at(node.inputs.at(kBiasInputIndex)).is_const)) {
      MS_LOG(ERROR) << "QAS InstanceNorm requires non-const x and const gamma/beta: " << node.name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {kDataInputIndex};
    result->trainable_input_indices = {kWeightInputIndex, kBiasInputIndex};
    result->retained_input_indices = {kDataInputIndex, kWeightInputIndex};
    result->retained_output_indices.clear();
    return RET_OK;
  }
};
}  // namespace

QasGradRuleRegistry *QasGradRuleRegistry::GetInstance() {
  static QasGradRuleRegistry registry;
  return &registry;
}

int QasGradRuleRegistry::Register(int primitive_type, GradRuleCreator creator, const std::string &builtin_custom_type) {
  MS_CHECK_TRUE_MSG(creator != nullptr, RET_NULL_PTR, "QAS grad rule creator is nullptr.");
  if (!(creators_.emplace(std::make_pair(primitive_type, builtin_custom_type), std::move(creator)).second)) {
    MS_LOG(ERROR) << "duplicate QAS grad rule registration: " << primitive_type
                  << ", custom_type=" << builtin_custom_type;
    return RET_ERROR;
  }
  return RET_OK;
}

std::unique_ptr<GradRule> QasGradRuleRegistry::Create(int primitive_type,
                                                      const std::string &builtin_custom_type) const {
  auto iter = creators_.find(std::make_pair(primitive_type, builtin_custom_type));
  return iter == creators_.end() ? nullptr : iter->second();
}

int RegisterBuiltinQasGradRules() {
  static bool registered = false;
  if (registered) {
    return RET_OK;
  }
  auto *registry = QasGradRuleRegistry::GetInstance();
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_MatMulFusion, []() { return std::make_unique<QasLinearGradRule>(); }),
    "register QAS MatMul grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_FullConnection, []() { return std::make_unique<QasLinearGradRule>(); }),
    "register QAS FullConnection grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_QuantDTypeCast, []() { return std::make_unique<QasDequantGradRule>(); }),
    "register QAS QuantDTypeCast grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(
      schema::PrimitiveType_Equal,
      []() { return std::make_unique<QasIndexedGradRule>(std::vector<size_t>{}, std::vector<size_t>{}); }),
    "register QAS Equal grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Activation,
                                       []() {
                                         return std::make_unique<QasIndexedGradRule>(
                                           std::vector<size_t>{kDataInputIndex}, std::vector<size_t>{kDataInputIndex});
                                       }),
                    "register QAS Activation grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_MaxPoolFusion,
                                       []() {
                                         return std::make_unique<QasIndexedGradRule>(
                                           std::vector<size_t>{kDataInputIndex}, std::vector<size_t>{kDataInputIndex});
                                       }),
                    "register QAS MaxPool grad rule failed.");
  for (auto primitive : {schema::PrimitiveType_Reshape, schema::PrimitiveType_Flatten, schema::PrimitiveType_Squeeze,
                         schema::PrimitiveType_Unsqueeze}) {
    MS_CHECK_RET_CODE(registry->Register(primitive,
                                         []() {
                                           return std::make_unique<QasIndexedGradRule>(
                                             std::vector<size_t>{kDataInputIndex}, std::vector<size_t>{});
                                         }),
                      "register QAS shape-only grad rule failed.");
  }
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Transpose,
                                       []() {
                                         return std::make_unique<QasIndexedGradRule>(
                                           std::vector<size_t>{kDataInputIndex}, std::vector<size_t>{});
                                       }),
                    "register QAS Transpose grad rule failed.");
  for (auto primitive : {schema::PrimitiveType_StridedSlice, schema::PrimitiveType_SliceFusion}) {
    MS_CHECK_RET_CODE(registry->Register(primitive,
                                         []() {
                                           return std::make_unique<QasIndexedGradRule>(
                                             std::vector<size_t>{kDataInputIndex}, std::vector<size_t>{});
                                         }),
                      "register QAS slice grad rule failed.");
  }
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Gather,
                                       []() {
                                         return std::make_unique<QasIndexedGradRule>(
                                           std::vector<size_t>{kDataInputIndex},
                                           std::vector<size_t>{kIndicesInputIndex});
                                       }),
                    "register QAS Gather grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_Conv2DFusion, []() { return std::make_unique<QasConvGradRule>(); }),
    "register QAS Conv2D grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(
                      schema::PrimitiveType_Custom, []() { return std::make_unique<QasConv3DGradRule>(); }, "Conv3D"),
                    "register QAS Conv3D grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_ReduceFusion, []() { return std::make_unique<QasReduceGradRule>(); }),
    "register QAS Reduce grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_Resize, []() { return std::make_unique<QasResizeGradRule>(); }),
    "register QAS Resize grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_PowFusion, []() { return std::make_unique<QasPowGradRule>(); }),
    "register QAS Pow grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_AddFusion, []() { return std::make_unique<QasAddGradRule>(); }),
    "register QAS Add grad rule failed.");

  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_InstanceNorm,
                                       []() { return std::make_unique<QasInstanceNormGradRule>(); }),
                    "register QAS InstanceNorm grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_BroadcastTo,
                                       []() {
                                         return std::make_unique<QasIndexedGradRule>(
                                           std::vector<size_t>{kDataInputIndex}, std::vector<size_t>{});
                                       }),
                    "register QAS BroadcastTo grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_DivFusion, []() { return std::make_unique<QasDivGradRule>(); }),
    "register QAS Div grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_Concat, []() { return std::make_unique<QasConcatGradRule>(); }),
    "register QAS Concat grad rule failed.");
  registered = true;
  return RET_OK;
}
}  // namespace mindspore::lite::micro
