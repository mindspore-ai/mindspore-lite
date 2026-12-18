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

#include "tools/converter/micro/coder/train/node_weight_selection.h"

#include <algorithm>
#include <sstream>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
bool ContainsNodeName(const std::vector<std::string> &node_names, const std::string &node_name) {
  return std::find(node_names.begin(), node_names.end(), node_name) != node_names.end();
}

std::string FormatForwardNodeNameList(const TrainingGraph &training_graph, size_t limit = 20) {
  std::ostringstream oss;
  size_t count = 0;
  for (const auto &forward_node : training_graph.forward_nodes) {
    if (training_graph.active_forward_nodes.find(forward_node.id) == training_graph.active_forward_nodes.end()) {
      continue;
    }
    if (count > 0) {
      oss << ", ";
    }
    oss << forward_node.name;
    ++count;
    if (count >= limit) {
      break;
    }
  }
  if (training_graph.active_forward_nodes.size() > limit) {
    oss << ", ...";
  }
  return oss.str();
}

bool HasTrainableWeightInput(const ForwardNode &forward_node, const GradRuleResult &result,
                             const TrainingGraph &training_graph) {
  for (auto input_index : result.trainable_input_indices) {
    if (input_index >= forward_node.inputs.size()) {
      continue;
    }
    const auto tensor_id = forward_node.inputs.at(input_index);
    if (tensor_id >= training_graph.forward_tensors.size()) {
      continue;
    }
    if (training_graph.forward_tensors.at(tensor_id).is_active_train_weight) {
      return true;
    }
  }
  return false;
}

WeightFrozenPolicy ToWeightFrozenPolicy(bool is_weight_frozen) {
  return is_weight_frozen ? WeightFrozenPolicy::kFrozen : WeightFrozenPolicy::kTrainable;
}

const char *WeightFrozenPolicyName(WeightFrozenPolicy policy) {
  switch (policy) {
    case WeightFrozenPolicy::kUnset:
      return "unset";
    case WeightFrozenPolicy::kTrainable:
      return "trainable";
    case WeightFrozenPolicy::kFrozen:
      return "frozen";
    default:
      return "unknown";
  }
}

}  // namespace

WeightFrozenPolicy GetForwardNodeWeightFrozenPolicy(const std::string &node_name) {
  const auto &train_param = Configurator::GetInstance()->train_param();
  if (!train_param.frozen_node.empty()) {
    return ToWeightFrozenPolicy(ContainsNodeName(train_param.frozen_node, node_name));
  }
  return WeightFrozenPolicy::kTrainable;
}

int MarkTrainableWeightFrozenPolicy(const ForwardNode &forward_node, const std::vector<size_t> &trainable_input_indices,
                                    WeightFrozenPolicy weight_frozen_policy, TrainingGraph *training_graph) {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  for (auto input_index : trainable_input_indices) {
    if (input_index >= forward_node.inputs.size()) {
      continue;
    }
    const auto tensor_id = forward_node.inputs.at(input_index);
    if (!(tensor_id < training_graph->forward_tensors.size())) {
      MS_LOG(ERROR) << "trainable tensor id is out of range: " << tensor_id;
      return RET_ERROR;
    }
    auto &tensor = training_graph->forward_tensors.at(tensor_id);
    if (!tensor.is_active_train_weight) {
      continue;
    }
    if (tensor.weight_frozen_policy != WeightFrozenPolicy::kUnset &&
        tensor.weight_frozen_policy != weight_frozen_policy) {
      MS_LOG(ERROR) << "shared active train weight has conflicting frozen policy: tensor=" << tensor.name
                    << ", node=" << forward_node.name
                    << ", previous_policy=" << WeightFrozenPolicyName(tensor.weight_frozen_policy)
                    << ", current_policy=" << WeightFrozenPolicyName(weight_frozen_policy);
      return RET_NOT_SUPPORT;
    }
    tensor.weight_frozen_policy = weight_frozen_policy;
  }
  return RET_OK;
}

int ValidateNodeWeightSelectionConfig(const TrainingGraph &training_graph, const AnalyzedGradRules &analyzed_rules) {
  const auto &train_param = Configurator::GetInstance()->train_param();
  const auto &node_names = train_param.frozen_node;
  constexpr auto config_name = "frozen_node";
  if (node_names.empty()) {
    return RET_OK;
  }

  for (const auto &node_name : node_names) {
    bool found_node = false;
    bool found_trainable_weight = false;
    for (const auto &forward_node : training_graph.forward_nodes) {
      if (training_graph.active_forward_nodes.find(forward_node.id) == training_graph.active_forward_nodes.end() ||
          forward_node.name != node_name) {
        continue;
      }
      found_node = true;
      auto rule_iter = analyzed_rules.find(forward_node.id);
      if (!(rule_iter != analyzed_rules.end())) {
        MS_LOG(ERROR) << "analyzed GradRule is missing for " << config_name << " node: " << node_name;
        return RET_ERROR;
      }
      if (HasTrainableWeightInput(forward_node, rule_iter->second, training_graph)) {
        found_trainable_weight = true;
      }
    }
    if (!(found_node)) {
      MS_LOG(ERROR) << config_name << " '" << node_name
                    << "' is not found in optimized LiteGraph. It may be misspelled, fused, "
                       "removed, or renamed by graph optimization. Available node names: "
                    << FormatForwardNodeNameList(training_graph);
      return RET_ERROR;
    }
    if (!(found_trainable_weight)) {
      MS_LOG(ERROR) << config_name << " '" << node_name << "' does not own any active train weight.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
