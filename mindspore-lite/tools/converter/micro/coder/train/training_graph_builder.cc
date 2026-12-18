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

#include "tools/converter/micro/coder/train/training_graph_builder.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/train/backward_reachability_analyzer.h"
#include "tools/converter/micro/coder/train/grad_accum_builder.h"
#include "tools/converter/micro/coder/train/grad_tensor_resolver.h"
#include "tools/converter/micro/coder/train/node_weight_selection.h"
#include "tools/converter/micro/coder/train/trainable_weight_resolver.h"
#include "tools/converter/micro/coder/train/training_backend_registry.h"

namespace mindspore::lite::micro {
namespace {
bool ContainsTensorId(const std::set<uint32_t> &tensor_ids, TrainTensorId tensor_id) {
  return tensor_id <= static_cast<TrainTensorId>(UINT32_MAX) &&
         tensor_ids.find(static_cast<uint32_t>(tensor_id)) != tensor_ids.end();
}

std::set<uint32_t> ToTensorIdSet(const std::vector<uint32_t> &tensor_ids) {
  return std::set<uint32_t>(tensor_ids.begin(), tensor_ids.end());
}

int CheckTensorId(uint32_t tensor_id, size_t tensor_count, const std::string &owner_name) {
  if (!(tensor_id < tensor_count)) {
    MS_LOG(ERROR) << "invalid tensor id " << tensor_id << " in " << owner_name << ", tensor_count: " << tensor_count;
    return RET_ERROR;
  }
  return RET_OK;
}

std::string LossName(LossType loss_type) {
  switch (loss_type) {
    case LossType::kSoftmaxCrossEntropy:
      return "SoftmaxCrossEntropy";
    case LossType::kMeanSquaredError:
      return "MeanSquaredError";
    case LossType::kCrossEntropy:
      return "CrossEntropy";
    case LossType::kNLLLoss:
      return "NLLLoss";
    case LossType::kBCEWithLogits:
      return "BCEWithLogits";
    case LossType::kNone:
      return "None";
    default:
      return "Unknown";
  }
}

TrainNodeId NextTrainNodeId(const TrainingGraph &training_graph) {
  return training_graph.forward_refs.size() + training_graph.loss_nodes.size() + training_graph.backward_nodes.size() +
         training_graph.grad_accum_nodes.size() + training_graph.optimizer_nodes.size();
}

bool IsFp32Tensor(const ForwardTensor &tensor) {
  return tensor.tensor != nullptr &&
         (tensor.tensor->data_type() == kNumberTypeFloat32 || tensor.tensor->data_type() == kNumberTypeFloat);
}

bool IsSupportedGradientForwardTensor(TrainMode mode, const ForwardTensor &tensor) {
  if (mode == TrainMode::kFp32) {
    return IsFp32Tensor(tensor);
  }
  if (mode != TrainMode::kQasInt8 || tensor.tensor == nullptr) {
    return false;
  }
  const auto dtype = tensor.tensor->data_type();
  return dtype == kNumberTypeFloat32 || dtype == kNumberTypeFloat || dtype == kNumberTypeInt8 ||
         dtype == kNumberTypeInt32;
}

std::set<size_t> IndexSet(const std::vector<size_t> &indices) {
  return std::set<size_t>(indices.begin(), indices.end());
}

bool SameGradRuleResult(const GradRuleResult &lhs, const GradRuleResult &rhs) {
  return IndexSet(lhs.differentiable_input_indices) == IndexSet(rhs.differentiable_input_indices) &&
         IndexSet(lhs.trainable_input_indices) == IndexSet(rhs.trainable_input_indices) &&
         IndexSet(lhs.retained_input_indices) == IndexSet(rhs.retained_input_indices) &&
         IndexSet(lhs.retained_output_indices) == IndexSet(rhs.retained_output_indices);
}

struct InputGradPlan {
  TrainTensorId tensor_id{0};
  GradTensorRole role{GradTensorRole::kUnknown};
};

using InputGradPlansByNode = std::map<TrainNodeId, std::vector<InputGradPlan>>;

// GradRule trainable inputs are parameter inputs (weight or bias),
// whose gradients are consumed by optimizer nodes when not frozen.
bool IsParameterInputIndex(const GradRuleResult &result, size_t input_index) {
  return std::find(result.trainable_input_indices.begin(), result.trainable_input_indices.end(), input_index) !=
         result.trainable_input_indices.end();
}

bool ShouldCreateInputGrad(const TrainingGraph &training_graph, const GradRuleResult &result, TrainTensorId tensor_id,
                           size_t input_index) {
  if (!IsParameterInputIndex(result, input_index)) {
    return true;
  }
  if (tensor_id >= training_graph.forward_tensors.size()) {
    return false;
  }
  return training_graph.forward_tensors.at(tensor_id).weight_frozen_policy != WeightFrozenPolicy::kFrozen;
}

int CollectInputGradPlans(const TrainingGraph &training_graph, const ForwardNode &forward_node,
                          const GradRuleResult &result, std::vector<InputGradPlan> *plans) {
  MS_CHECK_TRUE_MSG(plans != nullptr, RET_NULL_PTR, "input gradient plans is nullptr.");
  plans->clear();
  std::set<size_t> input_indices(result.differentiable_input_indices.begin(),
                                 result.differentiable_input_indices.end());
  input_indices.insert(result.trainable_input_indices.begin(), result.trainable_input_indices.end());
  for (auto input_index : input_indices) {
    if (!(input_index < forward_node.inputs.size())) {
      MS_LOG(ERROR) << "gradient input index is out of range: node=" << forward_node.name << ", index=" << input_index;
      return RET_ERROR;
    }
    const auto tensor_id = forward_node.inputs.at(input_index);
    if (!ShouldCreateInputGrad(training_graph, result, tensor_id, input_index)) {
      continue;
    }
    plans->push_back({tensor_id, IsParameterInputIndex(result, input_index) ? GradTensorRole::kParameterGrad
                                                                            : GradTensorRole::kActivationGrad});
  }
  return RET_OK;
}

int InitializeGradSlots(const AnalyzedGradRules &analyzed_rules, TrainingGraph *training_graph,
                        InputGradPlansByNode *input_grad_plans_by_node) {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(input_grad_plans_by_node != nullptr, RET_NULL_PTR, "input gradient plans map is nullptr.");
  MS_CHECK_TRUE_MSG(training_graph->loss_nodes.size() == 1, RET_ERROR,
                    "FP32 gradient slot initialization requires exactly one loss node.");
  const auto &loss_node = training_graph->loss_nodes.front();
  MS_CHECK_TRUE_MSG(loss_node.input_tensor_ids.size() == 1, RET_ERROR,
                    "FP32 loss node must have exactly one forward tensor input.");
  const auto loss_input_tensor_id = loss_node.input_tensor_ids.front();

  training_graph->grad_slots.clear();
  input_grad_plans_by_node->clear();
  for (auto tensor_id : training_graph->active_forward_tensors) {
    training_graph->grad_slots.emplace(tensor_id, GradSlot{tensor_id});
  }
  auto loss_slot_iter = training_graph->grad_slots.find(loss_input_tensor_id);
  MS_CHECK_TRUE_MSG(loss_slot_iter != training_graph->grad_slots.end(), RET_ERROR,
                    "loss input gradient slot does not exist.");
  ++loss_slot_iter->second.expected_source_count;

  TrainableWeightResolver weight_resolver;
  for (auto node_id : training_graph->active_forward_nodes) {
    MS_CHECK_TRUE_MSG(node_id < training_graph->forward_nodes.size(), RET_ERROR,
                      "active forward node id is out of range.");
    const auto &forward_node = training_graph->forward_nodes.at(node_id);
    auto rule_iter = analyzed_rules.find(node_id);
    if (!(rule_iter != analyzed_rules.end())) {
      MS_LOG(ERROR) << "analyzed FP32 GradRule is missing for active node: " << forward_node.name;
      return RET_ERROR;
    }
    const auto &result = rule_iter->second;
    MS_CHECK_RET_CODE(weight_resolver.Resolve(forward_node, result.trainable_input_indices, training_graph),
                      "resolve trainable weights failed: " << forward_node.name);
    MS_CHECK_RET_CODE(
      MarkTrainableWeightFrozenPolicy(forward_node, result.trainable_input_indices,
                                      GetForwardNodeWeightFrozenPolicy(forward_node.name), training_graph),
      "mark trainable weight frozen policy failed: " << forward_node.name);

    std::vector<InputGradPlan> input_grad_plans;
    MS_CHECK_RET_CODE(CollectInputGradPlans(*training_graph, forward_node, result, &input_grad_plans),
                      "collect input gradient plans failed: " << forward_node.name);
    for (const auto &plan : input_grad_plans) {
      auto slot_iter = training_graph->grad_slots.find(plan.tensor_id);
      if (!(slot_iter != training_graph->grad_slots.end())) {
        MS_LOG(ERROR) << "active input gradient slot does not exist: tensor_id=" << plan.tensor_id;
        return RET_ERROR;
      }
      ++slot_iter->second.expected_source_count;
    }
    auto emplace_result = input_grad_plans_by_node->emplace(node_id, std::move(input_grad_plans));
    if (!(emplace_result.second)) {
      MS_LOG(ERROR) << "duplicate input gradient plans for node: " << forward_node.name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace

bool TrainingGraphBuilder::IsConstTensor(const Tensor *tensor) {
  if (tensor == nullptr) {
    return false;
  }
  return tensor->category() == Category::CONST_TENSOR || tensor->category() == Category::CONST_SCALAR;
}

int TrainingGraphBuilder::Build(const CoderGraph &coder_graph,
                                const std::vector<std::unique_ptr<OperatorCoder>> &op_coders,
                                TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  training_graph->Clear();

  MS_CHECK_RET_CODE(BuildForwardDAG(coder_graph, op_coders, training_graph), "build forward DAG failed.");
  MS_CHECK_RET_CODE(BuildForwardRefs(training_graph), "build forward reference region failed.");
  MS_CHECK_RET_CODE(BuildLossRegion(coder_graph, training_graph), "build loss region failed.");
  MS_CHECK_RET_CODE(BuildBackwardRegion(training_graph), "build backward region failed.");
  MS_CHECK_RET_CODE(BuildGradAccumRegion(training_graph), "build gradient accumulation region failed.");
  MS_CHECK_RET_CODE(BuildOptimizerRegion(training_graph), "build optimizer region failed.");
  MS_LOG(INFO) << "build training graph success, forward refs: " << training_graph->forward_refs.size()
               << ", loss nodes: " << training_graph->loss_nodes.size()
               << ", backward nodes: " << training_graph->backward_nodes.size()
               << ", grad accum nodes: " << training_graph->grad_accum_nodes.size()
               << ", optimizer nodes: " << training_graph->optimizer_nodes.size();
  return RET_OK;
}

int TrainingGraphBuilder::BuildForwardDAG(const CoderGraph &coder_graph,
                                          const std::vector<std::unique_ptr<OperatorCoder>> &op_coders,
                                          TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");

  const auto *model = coder_graph.model();
  MS_CHECK_TRUE_MSG(model != nullptr, RET_NULL_PTR, "model is nullptr.");
  const auto &lite_nodes = model->graph_.all_nodes_;
  if (!(lite_nodes.size() == op_coders.size())) {
    MS_LOG(ERROR) << "lite node count " << lite_nodes.size() << " is not equal to op coder count " << op_coders.size();
    return RET_ERROR;
  }

  const auto all_tensors = coder_graph.all_tensors();
  const auto graph_inputs = ToTensorIdSet(coder_graph.input_indices());
  const auto graph_outputs = ToTensorIdSet(coder_graph.output_indices());

  training_graph->forward_tensors.reserve(all_tensors.size());
  for (size_t tensor_id = 0; tensor_id < all_tensors.size(); ++tensor_id) {
    Tensor *tensor = all_tensors.at(tensor_id);
    ForwardTensor forward_tensor;
    forward_tensor.id = tensor_id;
    forward_tensor.tensor = tensor;
    forward_tensor.name = tensor == nullptr ? ("tensor_" + std::to_string(tensor_id)) : tensor->tensor_name();
    forward_tensor.is_graph_input = ContainsTensorId(graph_inputs, tensor_id);
    forward_tensor.is_graph_output = ContainsTensorId(graph_outputs, tensor_id);
    forward_tensor.is_const = IsConstTensor(tensor);
    training_graph->forward_tensors.emplace_back(std::move(forward_tensor));
  }

  training_graph->forward_nodes.reserve(lite_nodes.size());
  for (size_t node_id = 0; node_id < lite_nodes.size(); ++node_id) {
    const auto *lite_node = lite_nodes.at(node_id);
    if (!(lite_node != nullptr)) {
      MS_LOG(ERROR) << "lite node is nullptr, node_id: " << node_id;
      return RET_NULL_PTR;
    }
    if (!(op_coders.at(node_id) != nullptr)) {
      MS_LOG(ERROR) << "op coder is nullptr, node_id: " << node_id;
      return RET_NULL_PTR;
    }

    ForwardNode forward_node;
    forward_node.id = node_id;
    forward_node.name = lite_node->name_;
    forward_node.primitive_type = lite_node->node_type_;
    forward_node.lite_node = lite_node;
    forward_node.op_coder = op_coders.at(node_id).get();

    for (auto input_id : lite_node->input_indices_) {
      MS_CHECK_RET_CODE(CheckTensorId(input_id, training_graph->forward_tensors.size(), lite_node->name_),
                        "check input tensor id failed.");
      forward_node.inputs.emplace_back(input_id);
      training_graph->forward_tensors.at(input_id).consumers.emplace_back(node_id);
    }

    for (auto output_id : lite_node->output_indices_) {
      MS_CHECK_RET_CODE(CheckTensorId(output_id, training_graph->forward_tensors.size(), lite_node->name_),
                        "check output tensor id failed.");
      auto &forward_tensor = training_graph->forward_tensors.at(output_id);
      if (!(forward_tensor.producer == kInvalidTrainNodeId)) {
        MS_LOG(ERROR) << "tensor " << output_id << " already has producer node " << forward_tensor.producer;
        return RET_ERROR;
      }
      forward_tensor.producer = node_id;
      forward_node.outputs.emplace_back(output_id);
    }

    training_graph->forward_nodes.emplace_back(std::move(forward_node));
  }

  size_t fanout_tensor_count = 0;
  for (const auto &forward_tensor : training_graph->forward_tensors) {
    if (forward_tensor.consumers.size() > 1) {
      ++fanout_tensor_count;
    }
    if (forward_tensor.is_graph_output) {
      if (!(forward_tensor.producer != kInvalidTrainNodeId || forward_tensor.is_graph_input ||
            forward_tensor.is_const)) {
        MS_LOG(ERROR) << "graph output tensor " << forward_tensor.id << " has no producer.";
        return RET_ERROR;
      }
    }
  }
  MS_LOG(INFO) << "build forward training graph success, nodes: " << training_graph->forward_nodes.size()
               << ", tensors: " << training_graph->forward_tensors.size()
               << ", fanout tensors: " << fanout_tensor_count;
  return RET_OK;
}

int TrainingGraphBuilder::BuildForwardRefs(TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  training_graph->forward_refs.reserve(training_graph->forward_nodes.size());
  for (const auto &forward_node : training_graph->forward_nodes) {
    TrainNode train_node;
    train_node.id = NextTrainNodeId(*training_graph);
    train_node.kind = TrainNodeKind::kForwardRef;
    train_node.phase = TrainExecutionPhase::kForward;
    train_node.name = forward_node.name;
    train_node.primitive_type = forward_node.primitive_type;
    train_node.forward_node_id = forward_node.id;
    train_node.forward_node = &forward_node;
    train_node.op_coder = forward_node.op_coder;
    train_node.input_tensor_ids = forward_node.inputs;
    train_node.output_tensor_ids = forward_node.outputs;
    training_graph->forward_refs.emplace_back(std::move(train_node));
  }
  MS_CHECK_TRUE_MSG(training_graph->forward_refs.size() == training_graph->forward_nodes.size(), RET_ERROR,
                    "forward reference count is not equal to forward node count.");
  return RET_OK;
}

int TrainingGraphBuilder::BuildLossRegion(const CoderGraph &coder_graph, TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  const auto &graph_output_ids = coder_graph.output_indices();
  MS_CHECK_TRUE_MSG(!graph_output_ids.empty(), RET_ERROR, "FP32 training graph requires one graph output for loss.");
  MS_CHECK_TRUE_MSG(graph_output_ids.size() == 1, RET_NOT_SUPPORT,
                    "multiple graph outputs require explicit loss head config "
                    "for FP32 training.");
  MS_CHECK_RET_CODE(CheckTensorId(graph_output_ids.front(), training_graph->forward_tensors.size(), "loss region"),
                    "check loss input tensor id failed.");

  const auto &train_param = Configurator::GetInstance()->train_param();
  MS_CHECK_TRUE_MSG(train_param.loss != LossType::kNone, RET_ERROR, "FP32 training loss type is not configured.");
  MS_CHECK_TRUE_MSG(!train_param.label_tensor_name.empty(), RET_ERROR,
                    "FP32 training label_tensor_name is not configured.");

  TrainNode loss_node;
  loss_node.id = NextTrainNodeId(*training_graph);
  loss_node.kind = TrainNodeKind::kLoss;
  loss_node.phase = TrainExecutionPhase::kLoss;
  loss_node.name = LossName(train_param.loss);
  loss_node.input_tensor_ids.emplace_back(graph_output_ids.front());
  const auto &loss_input_tensor = training_graph->forward_tensors.at(graph_output_ids.front());
  MS_CHECK_TRUE_MSG(loss_input_tensor.producer != kInvalidTrainNodeId, RET_NOT_SUPPORT,
                    "FP32 training loss input must be produced by a forward operator.");
  MS_CHECK_TRUE_MSG(loss_input_tensor.producer < training_graph->forward_nodes.size(), RET_ERROR,
                    "loss input producer id is out of range.");
  loss_node.forward_node_id = loss_input_tensor.producer;
  loss_node.forward_node = &training_graph->forward_nodes.at(loss_input_tensor.producer);
  training_graph->loss_nodes.emplace_back(std::move(loss_node));
  return RET_OK;
}

int TrainingGraphBuilder::ValidateGradRuleResult(const ForwardNode &forward_node, const GradRuleResult &result) const {
  const auto mode_name = TrainModeName(Configurator::GetInstance()->train_param().train_mode);
  const auto validate = [&forward_node](const std::vector<size_t> &indices, size_t limit, const std::string &category,
                                        const std::string &mode_name) -> int {
    std::set<size_t> unique_indices;
    for (auto index : indices) {
      if (!(index < limit)) {
        MS_LOG(ERROR) << mode_name << " GradRule " << category << " index is out of range: node=" << forward_node.name
                      << ", index=" << index << ", limit=" << limit;
        return RET_ERROR;
      }
      if (!(unique_indices.emplace(index).second)) {
        MS_LOG(ERROR) << mode_name << " GradRule has duplicate " << category << " index: node=" << forward_node.name
                      << ", index=" << index;
        return RET_ERROR;
      }
    }
    return RET_OK;
  };
  MS_CHECK_RET_CODE(
    validate(result.differentiable_input_indices, forward_node.inputs.size(), "differentiable input", mode_name),
    "validate differentiable input indices failed.");
  MS_CHECK_RET_CODE(validate(result.trainable_input_indices, forward_node.inputs.size(), "trainable input", mode_name),
                    "validate trainable input indices failed.");
  MS_CHECK_RET_CODE(validate(result.retained_input_indices, forward_node.inputs.size(), "retained input", mode_name),
                    "validate retained input indices failed.");
  MS_CHECK_RET_CODE(validate(result.retained_output_indices, forward_node.outputs.size(), "retained output", mode_name),
                    "validate retained output indices failed.");
  if (result.differentiable_input_indices.empty() && result.trainable_input_indices.empty()) {
    if (!(result.retained_input_indices.empty() && result.retained_output_indices.empty())) {
      MS_LOG(ERROR) << "empty " << mode_name << " GradRule may not retain forward tensors: node=" << forward_node.name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TrainingGraphBuilder::EvaluateGradRuleForAnalysis(const ForwardNode &forward_node,
                                                      const TrainingGraph &training_graph,
                                                      GradRuleResult *result) const {
  MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "GradRule result is nullptr.");
  const auto mode = Configurator::GetInstance()->train_param().train_mode;
  const auto mode_name = TrainModeName(mode);
  auto grad_rule = CreateGradRuleForMode(mode, forward_node);
  if (grad_rule == nullptr) {
    MS_LOG(ERROR) << mode_name << " training grad rule is not registered: node=" << forward_node.name
                  << ", primitive_type=" << forward_node.primitive_type;
    return RET_NOT_SUPPORT;
  }
  GradRuleContext context{&forward_node, &training_graph, {}};
  MS_CHECK_RET_CODE(grad_rule->Build(context, result),
                    "analyze " << mode_name << " grad rule failed: " << forward_node.name);
  MS_CHECK_RET_CODE(ValidateGradRuleResult(forward_node, *result),
                    "validate analyzed " << mode_name << " GradRule failed: " << forward_node.name);
  std::set<size_t> gradient_input_indices(result->differentiable_input_indices.begin(),
                                          result->differentiable_input_indices.end());
  gradient_input_indices.insert(result->trainable_input_indices.begin(), result->trainable_input_indices.end());
  for (auto input_index : gradient_input_indices) {
    const auto tensor_id = forward_node.inputs.at(input_index);
    const auto &forward_tensor = training_graph.forward_tensors.at(tensor_id);
    if (!(IsSupportedGradientForwardTensor(mode, forward_tensor))) {
      MS_LOG(ERROR) << mode_name
                    << " GradRule selected an unsupported forward tensor for "
                       "gradient analysis: node="
                    << forward_node.name << ", tensor=" << forward_tensor.name << ", id=" << tensor_id << ", dtype="
                    << (forward_tensor.tensor == nullptr ? kTypeUnknown : forward_tensor.tensor->data_type());
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}

int TrainingGraphBuilder::BuildBackwardRegion(TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(training_graph->loss_nodes.size() == 1, RET_ERROR,
                    "FP32 semantic backward IR requires exactly one loss node.");
  const auto mode = Configurator::GetInstance()->train_param().train_mode;
  const auto mode_name = TrainModeName(mode);
  MS_CHECK_RET_CODE(RegisterBuiltinGradRulesForMode(mode), "register builtin " << mode_name << " grad rules failed.");
  auto &loss_node = training_graph->loss_nodes.front();
  MS_CHECK_TRUE_MSG(loss_node.input_tensor_ids.size() == 1, RET_ERROR,
                    "FP32 loss node must have exactly one forward tensor input.");
  const auto loss_input_tensor_id = loss_node.input_tensor_ids.front();
  AnalyzedGradRules analyzed_rules;
  BackwardReachabilityAnalyzer reachability_analyzer;
  const GradRuleEvaluator evaluator = [this, training_graph](const ForwardNode &node, GradRuleResult *result) -> int {
    return EvaluateGradRuleForAnalysis(node, *training_graph, result);
  };
  MS_CHECK_RET_CODE(reachability_analyzer.Analyze(loss_input_tensor_id, evaluator, training_graph, &analyzed_rules),
                    "analyze backward reachability failed.");
  InputGradPlansByNode input_grad_plans_by_node;
  MS_CHECK_RET_CODE(InitializeGradSlots(analyzed_rules, training_graph, &input_grad_plans_by_node),
                    "initialize FP32 gradient slots failed.");
  MS_CHECK_RET_CODE(ValidateNodeWeightSelectionConfig(*training_graph, analyzed_rules),
                    "validate node weight selection config failed.");

  GradTensorResolver grad_resolver;
  GradAccumBuilder grad_accum_builder;
  const auto &loss_input_tensor = training_graph->forward_tensors.at(loss_input_tensor_id);
  if (!(IsFp32Tensor(loss_input_tensor))) {
    MS_LOG(ERROR) << "FP32 training loss input tensor must be Float32: tensor=" << loss_input_tensor.name
                  << ", id=" << loss_input_tensor.id;
    return RET_NOT_SUPPORT;
  }
  GradTensorId loss_seed_id = kInvalidGradTensorId;
  MS_CHECK_RET_CODE(grad_resolver.CreateLossSeed(loss_input_tensor_id, loss_node.id, training_graph, &loss_seed_id),
                    "create loss gradient seed failed.");
  MS_CHECK_RET_CODE(grad_accum_builder.AddContribution(loss_input_tensor_id, loss_seed_id, training_graph),
                    "add loss gradient seed failed.");
  loss_node.output_grad_ids.emplace_back(loss_seed_id);

  training_graph->backward_nodes.reserve(training_graph->forward_refs.size());
  for (auto iter = training_graph->forward_refs.rbegin(); iter != training_graph->forward_refs.rend(); ++iter) {
    MS_CHECK_TRUE_MSG(iter->forward_node != nullptr, RET_NULL_PTR, "forward reference node is nullptr.");
    if (training_graph->active_forward_nodes.find(iter->forward_node_id) ==
        training_graph->active_forward_nodes.end()) {
      continue;
    }
    std::vector<TrainTensorId> differentiable_output_tensor_ids;
    std::vector<GradTensorId> output_grad_ids;
    for (auto output_tensor_id : iter->output_tensor_ids) {
      auto slot_iter = training_graph->grad_slots.find(output_tensor_id);
      if (slot_iter == training_graph->grad_slots.end() || slot_iter->second.expected_source_count == 0) {
        continue;
      }
      GradTensorId output_grad_id = kInvalidGradTensorId;
      MS_CHECK_RET_CODE(grad_accum_builder.ResolveGradient(output_tensor_id, training_graph, &output_grad_id),
                        "resolve output gradient failed: node=" << iter->name << ", tensor_id=" << output_tensor_id);
      differentiable_output_tensor_ids.emplace_back(output_tensor_id);
      output_grad_ids.emplace_back(output_grad_id);
    }
    if (!(!output_grad_ids.empty())) {
      MS_LOG(ERROR) << "active FP32 training node has no differentiable output: node=" << iter->name;
      return RET_NOT_SUPPORT;
    }

    auto grad_rule = CreateGradRuleForMode(mode, *iter->forward_node);
    if (grad_rule == nullptr) {
      MS_LOG(ERROR) << mode_name << " training grad rule is not registered: node=" << iter->name << ", "
                    << NodeTypeIdentityOf(*iter->forward_node);
      return RET_NOT_SUPPORT;
    }
    GradRuleContext context{iter->forward_node, training_graph, output_grad_ids};
    GradRuleResult result;
    MS_CHECK_RET_CODE(grad_rule->Build(context, &result), "build FP32 grad rule failed: " << iter->name);
    MS_CHECK_RET_CODE(ValidateGradRuleResult(*iter->forward_node, result),
                      "validate constructed FP32 GradRule failed: " << iter->name);
    auto analyzed_iter = analyzed_rules.find(iter->forward_node_id);
    if (!(analyzed_iter != analyzed_rules.end())) {
      MS_LOG(ERROR) << "analyzed FP32 GradRule is missing during construction: node=" << iter->name;
      return RET_ERROR;
    }
    if (!(SameGradRuleResult(analyzed_iter->second, result))) {
      MS_LOG(ERROR) << "FP32 GradRule changed between analysis and construction: node=" << iter->name;
      return RET_ERROR;
    }

    TrainNode backward_node;
    backward_node.id = NextTrainNodeId(*training_graph);
    backward_node.kind = TrainNodeKind::kBackward;
    backward_node.phase = TrainExecutionPhase::kBackward;
    backward_node.name = iter->name;
    backward_node.primitive_type = iter->forward_node->primitive_type;
    backward_node.forward_node_id = iter->forward_node_id;
    backward_node.forward_node = iter->forward_node;
    backward_node.op_coder = iter->op_coder;
    backward_node.input_tensor_ids = differentiable_output_tensor_ids;
    backward_node.input_grad_ids = output_grad_ids;
    for (auto grad_id : output_grad_ids) {
      training_graph->grad_tensors.at(grad_id).consumers.emplace_back(backward_node.id);
    }

    TrainableWeightResolver weight_resolver;
    MS_CHECK_RET_CODE(weight_resolver.Resolve(*iter->forward_node, result.trainable_input_indices, training_graph),
                      "resolve trainable weights failed: " << iter->name);
    MS_CHECK_RET_CODE(MarkTrainableWeightFrozenPolicy(*iter->forward_node, result.trainable_input_indices,
                                                      GetForwardNodeWeightFrozenPolicy(iter->name), training_graph),
                      "mark trainable weight frozen policy failed: " << iter->name);

    for (auto input_index : result.retained_input_indices) {
      if (!(input_index < iter->input_tensor_ids.size())) {
        MS_LOG(ERROR) << "retained input index is out of range: node=" << iter->name << ", index=" << input_index;
        return RET_ERROR;
      }
      auto tensor_id = iter->input_tensor_ids.at(input_index);
      backward_node.required_forward_tensor_ids.emplace_back(tensor_id);
      training_graph->retain_forward_tensors.emplace(tensor_id);
    }
    for (auto output_index : result.retained_output_indices) {
      if (!(output_index < iter->output_tensor_ids.size())) {
        MS_LOG(ERROR) << "retained output index is out of range: node=" << iter->name << ", index=" << output_index;
        return RET_ERROR;
      }
      auto tensor_id = iter->output_tensor_ids.at(output_index);
      backward_node.required_forward_tensor_ids.emplace_back(tensor_id);
      training_graph->retain_forward_tensors.emplace(tensor_id);
    }

    const auto input_grad_plans_iter = input_grad_plans_by_node.find(iter->forward_node_id);
    if (!(input_grad_plans_iter != input_grad_plans_by_node.end())) {
      MS_LOG(ERROR) << "input gradient plans are missing for node: " << iter->name;
      return RET_ERROR;
    }
    for (const auto &plan : input_grad_plans_iter->second) {
      const auto &forward_tensor = training_graph->forward_tensors.at(plan.tensor_id);
      if (!(IsSupportedGradientForwardTensor(mode, forward_tensor))) {
        MS_LOG(ERROR) << mode_name
                      << " GradRule selected an unsupported forward tensor for "
                         "gradient: node="
                      << iter->name << ", tensor=" << forward_tensor.name << ", id=" << plan.tensor_id << ", dtype="
                      << (forward_tensor.tensor == nullptr ? kTypeUnknown : forward_tensor.tensor->data_type());
        return RET_NOT_SUPPORT;
      }
      GradTensorId produced_grad_id = kInvalidGradTensorId;
      MS_CHECK_RET_CODE(grad_resolver.CreateContribution(plan.tensor_id, plan.role, backward_node.id, training_graph,
                                                         &produced_grad_id),
                        "create backward gradient contribution failed: " << iter->name);
      backward_node.output_tensor_ids.emplace_back(plan.tensor_id);
      backward_node.output_grad_ids.emplace_back(produced_grad_id);
      MS_CHECK_RET_CODE(grad_accum_builder.AddContribution(plan.tensor_id, produced_grad_id, training_graph),
                        "add backward gradient contribution failed: " << iter->name);
    }
    training_graph->backward_nodes.emplace_back(std::move(backward_node));
  }
  return RET_OK;
}

int TrainingGraphBuilder::BuildGradAccumRegion(TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  GradAccumBuilder grad_accum_builder;
  for (const auto &item : training_graph->grad_slots) {
    auto tensor_id = item.first;
    const auto &slot = item.second;
    if (slot.expected_source_count == 0) {
      continue;
    }
    if (!(slot.received_source_count == slot.expected_source_count)) {
      MS_LOG(ERROR) << "gradient source count is incomplete: tensor_id=" << tensor_id
                    << ", expected=" << slot.expected_source_count << ", received=" << slot.received_source_count;
      return RET_ERROR;
    }
    if (!slot.resolved) {
      GradTensorId resolved_grad_id = kInvalidGradTensorId;
      MS_CHECK_RET_CODE(grad_accum_builder.ResolveGradient(tensor_id, training_graph, &resolved_grad_id),
                        "resolve terminal gradient failed: tensor_id=" << tensor_id);
    }
    if (slot.requires_accumulation) {
      training_graph->retain_forward_tensors.emplace(tensor_id);
    }
  }
  return RET_OK;
}

int TrainingGraphBuilder::BuildOptimizerRegion(TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  const auto optimizer = Configurator::GetInstance()->train_param().optimizer;
  MS_CHECK_TRUE_MSG(optimizer == OptimizerType::kSgdWithMomentum || optimizer == OptimizerType::kAdam, RET_NOT_SUPPORT,
                    "FP32 TrainingGraph does not support the configured optimizer.");
  const std::string optimizer_suffix = optimizer == OptimizerType::kAdam ? "_adam" : "_sgd_momentum";

  std::vector<TrainNodeId> optimizer_node_ids;
  for (const auto &tensor : training_graph->forward_tensors) {
    if (!tensor.is_active_train_weight) {
      continue;
    }
    if (tensor.weight_frozen_policy == WeightFrozenPolicy::kFrozen) {
      MS_LOG(INFO) << "skip frozen active train weight optimizer: " << tensor.name;
      continue;
    }
    auto grad_iter = training_graph->grad_map.find(tensor.id);
    if (!(grad_iter != training_graph->grad_map.end())) {
      MS_LOG(ERROR) << "trainable tensor has no resolved parameter gradient: " << tensor.name;
      return RET_ERROR;
    }
    const auto grad_id = grad_iter->second;
    if (!(grad_id < training_graph->grad_tensors.size())) {
      MS_LOG(ERROR) << "optimizer gradient id is out of range: " << tensor.name;
      return RET_ERROR;
    }

    TrainNode optimizer_node;
    optimizer_node.id = NextTrainNodeId(*training_graph);
    optimizer_node.kind = TrainNodeKind::kOptimizer;
    optimizer_node.phase = TrainExecutionPhase::kOptimizer;
    optimizer_node.name = tensor.name + optimizer_suffix;
    optimizer_node.input_tensor_ids.emplace_back(tensor.id);
    optimizer_node.input_grad_ids.emplace_back(grad_id);
    training_graph->grad_tensors.at(grad_id).consumers.emplace_back(optimizer_node.id);
    optimizer_node_ids.emplace_back(optimizer_node.id);
    training_graph->optimizer_nodes.emplace_back(std::move(optimizer_node));
  }

  MS_CHECK_TRUE_MSG(!optimizer_node_ids.empty(), RET_ERROR, "training graph has no optimizer nodes.");
  TrainNode repack_node;
  repack_node.id = NextTrainNodeId(*training_graph);
  repack_node.kind = TrainNodeKind::kWeightRepack;
  repack_node.phase = TrainExecutionPhase::kOptimizer;
  repack_node.name = "RepackTrainWeight";
  repack_node.control_predecessors = optimizer_node_ids;
  training_graph->optimizer_nodes.emplace_back(std::move(repack_node));
  return RET_OK;
}
}  // namespace mindspore::lite::micro
