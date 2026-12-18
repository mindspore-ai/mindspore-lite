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

#include "tools/converter/micro/coder/train/fp32_grad_rule_registry.h"
#include <utility>
#include <cfloat>
#include "nnacl_c/lstm_parameter.h"
#include "include/errorcode.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "nnacl_c/matmul_parameter.h"
#include "nnacl_c/reduce_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kLstmInputCount = 6;
constexpr size_t kLstmBiasInputIndex = 3;
constexpr size_t kBinaryInputCount = 2;
constexpr size_t kLinearMaximumInputCount = 3;
constexpr size_t kBiasInputIndex = 2;

class IndexedGradRule final : public GradRule {
 public:
  IndexedGradRule(std::vector<size_t> differentiable, std::vector<size_t> trainable,
                  std::vector<size_t> retained_inputs, std::vector<size_t> retained_outputs = {})
      : differentiable_(std::move(differentiable)),
        trainable_(std::move(trainable)),
        retained_inputs_(std::move(retained_inputs)),
        retained_outputs_(std::move(retained_outputs)) {}

  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr, RET_NULL_PTR, "forward node is nullptr.");
    MS_CHECK_TRUE_MSG(context.training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
    MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "grad rule result is nullptr.");
    result->differentiable_input_indices = differentiable_;
    result->trainable_input_indices = trainable_;
    result->retained_input_indices = retained_inputs_;
    result->retained_output_indices = retained_outputs_;
    return RET_OK;
  }

 private:
  std::vector<size_t> differentiable_;
  std::vector<size_t> trainable_;
  std::vector<size_t> retained_inputs_;
  std::vector<size_t> retained_outputs_;
};

class LinearGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.forward_node->op_coder != nullptr &&
                        context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "linear forward node, coder, training graph, or GradRule result is nullptr.");
    const auto &node = *context.forward_node;
    if (!(node.inputs.size() >= kBinaryInputCount && node.inputs.size() <= kLinearMaximumInputCount &&
          node.outputs.size() == 1)) {
      MS_LOG(ERROR) << "FP32 linear backward requires data, weight, optional bias and one output: node=" << node.name
                    << ", inputs=" << node.inputs.size() << ", outputs=" << node.outputs.size();
      return RET_NOT_SUPPORT;
    }
    const auto *parameter = reinterpret_cast<const MatMulParameter *>(node.op_coder->get_parameter());
    if (!(parameter != nullptr)) {
      MS_LOG(ERROR) << "linear parameter is nullptr: node=" << node.name;
      return RET_NULL_PTR;
    }
    result->differentiable_input_indices = {0};
    result->trainable_input_indices = {1};
    if (node.inputs.size() == kLinearMaximumInputCount) {
      result->trainable_input_indices.emplace_back(kBiasInputIndex);
    }
    result->retained_input_indices = {0, 1};
    result->retained_output_indices.clear();
    if (parameter->act_type_ != ActType_No) {
      result->retained_output_indices.emplace_back(0);
    }
    return RET_OK;
  }
};

class LSTMGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.forward_node->op_coder != nullptr, RET_NULL_PTR,
                      "LSTM forward node or operator coder is nullptr.");
    MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "LSTM GradRule result is nullptr.");
    const auto &node = *context.forward_node;
    const auto *parameter = reinterpret_cast<const LstmParameter *>(node.op_coder->get_parameter());
    if (!(parameter != nullptr)) {
      MS_LOG(ERROR) << "LSTM parameter is nullptr: node=" << node.name;
      return RET_NULL_PTR;
    }
    if (parameter->bidirectional_) {
      MS_LOG(ERROR) << "FP32 LSTM backward only supports unidirectional: node=" << node.name;
      return RET_NOT_SUPPORT;
    }
    if (!(parameter->zoneout_cell_ >= -FLT_EPSILON && parameter->zoneout_cell_ <= FLT_EPSILON) ||
        !(parameter->zoneout_hidden_ >= -FLT_EPSILON && parameter->zoneout_hidden_ <= FLT_EPSILON)) {
      MS_LOG(ERROR) << "FP32 LSTM backward does not support zoneout: node=" << node.name
                    << ", zoneout_cell=" << parameter->zoneout_cell_
                    << ", zoneout_hidden=" << parameter->zoneout_hidden_;
      return RET_NOT_SUPPORT;
    }
    if (parameter->project_size_ != 0) {
      MS_LOG(ERROR) << "FP32 LSTM backward does not support projection: node=" << node.name
                    << ", project_size=" << parameter->project_size_;
      return RET_NOT_SUPPORT;
    }
    if (!(node.inputs.size() == kLstmInputCount)) {
      MS_LOG(ERROR) << "FP32 LSTM backward requires exactly six inputs (x, w_i, w_h, bias, init_h, init_c): node="
                    << node.name << ", inputs=" << node.inputs.size();
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {0};
    result->trainable_input_indices = {1, 2};
    if (parameter->has_bias_ && node.inputs.size() > kLstmBiasInputIndex) {
      result->trainable_input_indices.emplace_back(kLstmBiasInputIndex);
    }
    // The backward recomputes the full forward recurrence, so every forward
    // input has to stay alive; no forward output is needed.
    result->retained_input_indices = {0, 1, 2, 3, 4, 5};
    result->retained_output_indices.clear();
    return RET_OK;
  }
};

class ArithmeticGradRule final : public GradRule {
 public:
  explicit ArithmeticGradRule(std::vector<size_t> retained, bool may_have_fused_activation = false)
      : retained_(std::move(retained)), may_have_fused_activation_(may_have_fused_activation) {}

  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.forward_node->op_coder != nullptr, RET_NULL_PTR,
                      "arithmetic forward node or coder is nullptr.");
    MS_CHECK_TRUE_MSG(context.training_graph != nullptr, RET_NULL_PTR, "arithmetic training graph is nullptr.");
    MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "arithmetic GradRule result is nullptr.");
    const auto &forward_node = *context.forward_node;
    const auto &forward_tensors = context.training_graph->forward_tensors;
    result->differentiable_input_indices.clear();
    result->trainable_input_indices.clear();
    result->retained_input_indices = retained_;
    for (size_t input_index = 0; input_index < forward_node.inputs.size(); ++input_index) {
      const auto tensor_id = forward_node.inputs.at(input_index);
      if (forward_tensors.at(tensor_id).is_const) {
        result->trainable_input_indices.emplace_back(input_index);
      } else {
        result->differentiable_input_indices.emplace_back(input_index);
      }
    }
    result->retained_output_indices.clear();
    if (may_have_fused_activation_) {
      const auto *parameter = reinterpret_cast<const ArithmeticParameter *>(forward_node.op_coder->get_parameter());
      if (!(parameter != nullptr)) {
        MS_LOG(ERROR) << "arithmetic parameter is nullptr: node=" << forward_node.name;
        return RET_NULL_PTR;
      }
      if (parameter->activation_type_ != ActType_No) {
        result->retained_output_indices.emplace_back(0);
      }
    }
    return RET_OK;
  }

 private:
  std::vector<size_t> retained_;
  bool may_have_fused_activation_{false};
};

class ReduceGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.forward_node->op_coder != nullptr && result != nullptr,
                      RET_NULL_PTR, "Reduce forward node, coder, or result is nullptr.");
    const auto *parameter = reinterpret_cast<const ReduceParameter *>(context.forward_node->op_coder->get_parameter());
    if (!(parameter != nullptr)) {
      MS_LOG(ERROR) << "Reduce parameter is nullptr: " << context.forward_node->name;
      return RET_NULL_PTR;
    }
    if (!(parameter->mode_ == static_cast<int>(schema::ReduceMode_ReduceSum) ||
          parameter->mode_ == static_cast<int>(schema::ReduceMode_ReduceMean))) {
      MS_LOG(ERROR) << "FP32 Reduce backward only supports ReduceSum and ReduceMean: " << context.forward_node->name;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {0};
    result->trainable_input_indices.clear();
    result->retained_input_indices.clear();
    return RET_OK;
  }
};

class Conv2DGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && result != nullptr, RET_NULL_PTR,
                      "Conv2D forward node or GradRule result is nullptr.");
    if (context.forward_node->inputs.size() != kBinaryInputCount || context.forward_node->outputs.size() != 1) {
      MS_LOG(ERROR) << "FP32 Conv2D backward only supports two inputs (x, "
                       "weight), no bias, and one output: node="
                    << context.forward_node->name << ", inputs=" << context.forward_node->inputs.size()
                    << ", outputs=" << context.forward_node->outputs.size();
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices = {0};
    result->trainable_input_indices = {1};
    result->retained_input_indices = {0, 1};
    return RET_OK;
  }
};

bool IsFloatingType(TypeId type) {
  return type == kNumberTypeFloat || type == kNumberTypeFloat16 || type == kNumberTypeFloat32 ||
         type == kNumberTypeFloat64;
}

bool IsDiscreteType(TypeId type) {
  switch (type) {
    case kNumberTypeBool:
    case kNumberTypeInt:
    case kNumberTypeInt8:
    case kNumberTypeInt16:
    case kNumberTypeInt32:
    case kNumberTypeInt64:
    case kNumberTypeUInt:
    case kNumberTypeUInt8:
    case kNumberTypeUInt16:
    case kNumberTypeUInt32:
    case kNumberTypeUInt64:
      return true;
    default:
      return false;
  }
}

class CastGradRule final : public GradRule {
 public:
  int Build(const GradRuleContext &context, GradRuleResult *result) const override {
    MS_CHECK_TRUE_MSG(context.forward_node != nullptr && context.training_graph != nullptr && result != nullptr,
                      RET_NULL_PTR, "Cast forward node, training graph, or GradRule result is nullptr.");
    const auto &node = *context.forward_node;
    // Some converter paths materialize the destination dtype as an additional
    // structural input. Only input 0 carries data and can be a gradient edge.
    if (!(!node.inputs.empty() && node.outputs.size() == 1)) {
      MS_LOG(ERROR) << "FP32 Cast boundary requires a data input and one output: node=" << node.name;
      return RET_NOT_SUPPORT;
    }
    const auto &tensors = context.training_graph->forward_tensors;
    if (!(node.inputs.front() < tensors.size() && node.outputs.front() < tensors.size())) {
      MS_LOG(ERROR) << "Cast tensor id is out of range: node=" << node.name;
      return RET_ERROR;
    }
    const auto *input = tensors.at(node.inputs.front()).tensor;
    const auto *output = tensors.at(node.outputs.front()).tensor;
    if (!(input != nullptr && output != nullptr)) {
      MS_LOG(ERROR) << "Cast input or output tensor is nullptr: node=" << node.name;
      return RET_NULL_PTR;
    }
    const auto input_type = input->data_type();
    const auto output_type = output->data_type();
    const bool input_is_fp32 = input_type == kNumberTypeFloat || input_type == kNumberTypeFloat32;
    const bool output_is_fp32 = output_type == kNumberTypeFloat || output_type == kNumberTypeFloat32;
    if ((IsFloatingType(input_type) && !input_is_fp32) || (IsFloatingType(output_type) && !output_is_fp32)) {
      MS_LOG(ERROR) << "non-FP32 Cast precision is not supported in FP32 "
                       "TrainingGraph: node="
                    << node.name << ", input_type=" << input_type << ", output_type=" << output_type;
      return RET_NOT_SUPPORT;
    }
    if (input_is_fp32 && output_is_fp32) {
      if (!(input->shape() == output->shape())) {
        MS_LOG(ERROR) << "FP32 Cast identity backward requires equal input/output shapes: node=" << node.name;
        return RET_NOT_SUPPORT;
      }
      result->differentiable_input_indices = {0};
      result->trainable_input_indices.clear();
      result->retained_input_indices.clear();
      result->retained_output_indices.clear();
      return RET_OK;
    }
    if (!((input_is_fp32 || IsDiscreteType(input_type)) && (output_is_fp32 || IsDiscreteType(output_type)))) {
      MS_LOG(ERROR) << "unsupported Cast dtype boundary in FP32 TrainingGraph: node=" << node.name
                    << ",input_type=" << input_type << ", output_type=" << output_type;
      return RET_NOT_SUPPORT;
    }
    result->differentiable_input_indices.clear();
    result->trainable_input_indices.clear();
    result->retained_input_indices.clear();
    result->retained_output_indices.clear();
    return RET_OK;
  }
};
}  // namespace

Fp32GradRuleRegistry *Fp32GradRuleRegistry::GetInstance() {
  static Fp32GradRuleRegistry registry;
  return &registry;
}

int Fp32GradRuleRegistry::Register(int primitive_type, GradRuleCreator creator) {
  MS_CHECK_TRUE_MSG(creator != nullptr, RET_NULL_PTR, "grad rule creator is nullptr.");
  auto result = creators_.emplace(primitive_type, std::move(creator));
  if (!result.second) {
    MS_LOG(ERROR) << "duplicate FP32 grad rule registration: " << primitive_type;
    return RET_ERROR;
  }
  return RET_OK;
}

std::unique_ptr<GradRule> Fp32GradRuleRegistry::Create(int primitive_type) const {
  auto iter = creators_.find(primitive_type);
  return iter == creators_.end() ? nullptr : iter->second();
}

int RegisterBuiltinFp32GradRules() {
  static bool registered = false;
  if (registered) {
    return RET_OK;
  }
  auto *registry = Fp32GradRuleRegistry::GetInstance();
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_MatMulFusion, []() { return std::make_unique<LinearGradRule>(); }),
    "register MatMulFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_FullConnection, []() { return std::make_unique<LinearGradRule>(); }),
    "register FullConnection FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_Conv2DFusion, []() { return std::make_unique<Conv2DGradRule>(); }),
    "register Conv2DFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Activation,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{0});
                                       }),
                    "register Activation FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_LSTM, []() { return std::make_unique<LSTMGradRule>(); }),
                    "register LSTM FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_InstanceNorm,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(std::vector<size_t>{0},
                                                                                  std::vector<size_t>{1, 2},
                                                                                  std::vector<size_t>{0, 1});
                                       }),
                    "register InstanceNorm FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_BroadcastTo,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register BroadcastTo FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Reshape,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Reshape FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Flatten,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Flatten FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Squeeze,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Squeeze FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Unsqueeze,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Unsqueeze FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_StridedSlice,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register StridedSlice FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_PadFusion,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register PadFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Concat,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0, 1}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Concat FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Transpose,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Transpose FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_AddFusion,
                       []() { return std::make_unique<ArithmeticGradRule>(std::vector<size_t>{}, true); }),
    "register AddFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_SubFusion,
                       []() { return std::make_unique<ArithmeticGradRule>(std::vector<size_t>{}, true); }),
    "register SubFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Abs,
                                       []() { return std::make_unique<ArithmeticGradRule>(std::vector<size_t>{0}); }),
                    "register Abs FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Floor,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Floor FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Sign,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Sign FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_MulFusion,
                       []() { return std::make_unique<ArithmeticGradRule>(std::vector<size_t>{0, 1}, true); }),
    "register MulFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_DivFusion,
                       []() { return std::make_unique<ArithmeticGradRule>(std::vector<size_t>{0, 1}, true); }),
    "register DivFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(
    registry->Register(schema::PrimitiveType_ReduceFusion, []() { return std::make_unique<ReduceGradRule>(); }),
    "register ReduceFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_TopKFusion,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{0}, std::vector<size_t>{}, std::vector<size_t>{},
                                           std::vector<size_t>{1});
                                       }),
                    "register TopKFusion FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Cast, []() { return std::make_unique<CastGradRule>(); }),
                    "register Cast FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Equal,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Equal FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_Greater,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register Greater FP32 grad rule failed.");
  MS_CHECK_RET_CODE(registry->Register(schema::PrimitiveType_GreaterEqual,
                                       []() {
                                         return std::make_unique<IndexedGradRule>(
                                           std::vector<size_t>{}, std::vector<size_t>{}, std::vector<size_t>{});
                                       }),
                    "register GreaterEqual FP32 grad rule failed.");
  registered = true;
  return RET_OK;
}
}  // namespace mindspore::lite::micro
