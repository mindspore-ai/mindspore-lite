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

#include "tools/converter/micro/coder/train/training_graph_scheduler.h"
#include <algorithm>
#include <set>
#include <utility>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
constexpr int kBackwardPhaseOrder = 2;
constexpr int kOptimizerPhaseOrder = 3;
constexpr int kUnknownPhaseOrder = 99;

struct NodeOrderKey {
  int phase{0};
  TrainNodeId node_id{kInvalidTrainNodeId};

  bool operator<(const NodeOrderKey &other) const {
    return phase == other.phase ? node_id < other.node_id : phase < other.phase;
  }
};

int PhaseOrder(TrainExecutionPhase phase) {
  switch (phase) {
    case TrainExecutionPhase::kForward:
      return 0;
    case TrainExecutionPhase::kLoss:
      return 1;
    case TrainExecutionPhase::kBackward:
      return kBackwardPhaseOrder;
    case TrainExecutionPhase::kOptimizer:
      return kOptimizerPhaseOrder;
    default:
      return kUnknownPhaseOrder;
  }
}

int RegisterNodes(const std::vector<TrainNode> &nodes, std::map<TrainNodeId, const TrainNode *> *node_map,
                  std::map<TrainNodeId, size_t> *indegrees, std::map<TrainNodeId, std::set<TrainNodeId>> *successors) {
  MS_CHECK_TRUE_MSG(node_map != nullptr, RET_NULL_PTR, "schedule node map is nullptr.");
  MS_CHECK_TRUE_MSG(indegrees != nullptr, RET_NULL_PTR, "schedule indegrees are nullptr.");
  MS_CHECK_TRUE_MSG(successors != nullptr, RET_NULL_PTR, "schedule successors are nullptr.");
  for (const auto &node : nodes) {
    if (!(node.id != kInvalidTrainNodeId)) {
      MS_LOG(ERROR) << "training node id is invalid: " << node.name;
      return RET_ERROR;
    }
    if (!(node_map->emplace(node.id, &node).second)) {
      MS_LOG(ERROR) << "duplicate training node id: " << node.id;
      return RET_ERROR;
    }
    indegrees->emplace(node.id, 0);
    successors->emplace(node.id, std::set<TrainNodeId>{});
  }
  return RET_OK;
}

int AddEdge(TrainNodeId producer, TrainNodeId consumer, const std::map<TrainNodeId, const TrainNode *> &node_map,
            std::map<TrainNodeId, size_t> *indegrees, std::map<TrainNodeId, std::set<TrainNodeId>> *successors) {
  MS_CHECK_TRUE_MSG(indegrees != nullptr, RET_NULL_PTR, "schedule indegrees are nullptr.");
  MS_CHECK_TRUE_MSG(successors != nullptr, RET_NULL_PTR, "schedule successors are nullptr.");
  if (!(node_map.find(producer) != node_map.end())) {
    MS_LOG(ERROR) << "schedule producer node does not exist: " << producer;
    return RET_ERROR;
  }
  if (!(node_map.find(consumer) != node_map.end())) {
    MS_LOG(ERROR) << "schedule consumer node does not exist: " << consumer;
    return RET_ERROR;
  }
  if (producer == consumer) {
    MS_LOG(ERROR) << "training schedule contains a self edge: node_id=" << producer;
    return RET_ERROR;
  }
  if (successors->at(producer).emplace(consumer).second) {
    ++indegrees->at(consumer);
  }
  return RET_OK;
}
}  // namespace

void TrainingExecutionSchedule::Clear() {
  steps.clear();
  node_to_step.clear();
}

int TrainingGraphScheduler::Build(const TrainingGraph &training_graph, TrainingExecutionSchedule *schedule) const {
  MS_CHECK_TRUE_MSG(schedule != nullptr, RET_NULL_PTR, "training execution schedule is nullptr.");
  schedule->Clear();

  std::map<TrainNodeId, const TrainNode *> node_map;
  std::map<TrainNodeId, size_t> indegrees;
  std::map<TrainNodeId, std::set<TrainNodeId>> successors;
  MS_CHECK_RET_CODE(RegisterNodes(training_graph.forward_refs, &node_map, &indegrees, &successors),
                    "register forward schedule nodes failed.");
  MS_CHECK_RET_CODE(RegisterNodes(training_graph.loss_nodes, &node_map, &indegrees, &successors),
                    "register loss schedule nodes failed.");
  MS_CHECK_RET_CODE(RegisterNodes(training_graph.backward_nodes, &node_map, &indegrees, &successors),
                    "register backward schedule nodes failed.");
  MS_CHECK_RET_CODE(RegisterNodes(training_graph.grad_accum_nodes, &node_map, &indegrees, &successors),
                    "register gradient accumulation schedule nodes failed.");
  MS_CHECK_RET_CODE(RegisterNodes(training_graph.optimizer_nodes, &node_map, &indegrees, &successors),
                    "register optimizer schedule nodes failed.");

  std::map<TrainNodeId, TrainNodeId> forward_ref_ids;
  for (const auto &node : training_graph.forward_refs) {
    if (!(node.forward_node_id != kInvalidTrainNodeId)) {
      MS_LOG(ERROR) << "forward reference has no forward node id: " << node.name;
      return RET_ERROR;
    }
    if (!(forward_ref_ids.emplace(node.forward_node_id, node.id).second)) {
      MS_LOG(ERROR) << "duplicate forward reference node id: " << node.forward_node_id;
      return RET_ERROR;
    }
  }

  for (const auto &tensor : training_graph.forward_tensors) {
    if (tensor.producer == kInvalidTrainNodeId) {
      continue;
    }
    auto producer_iter = forward_ref_ids.find(tensor.producer);
    if (!(producer_iter != forward_ref_ids.end())) {
      MS_LOG(ERROR) << "forward tensor producer reference does not exist: tensor_id=" << tensor.id;
      return RET_ERROR;
    }
    for (auto consumer_id : tensor.consumers) {
      auto consumer_iter = forward_ref_ids.find(consumer_id);
      if (!(consumer_iter != forward_ref_ids.end())) {
        MS_LOG(ERROR) << "forward tensor consumer reference does not exist: tensor_id=" << tensor.id;
        return RET_ERROR;
      }
      MS_CHECK_RET_CODE(AddEdge(producer_iter->second, consumer_iter->second, node_map, &indegrees, &successors),
                        "add forward schedule edge failed.");
    }
    for (const auto &loss_node : training_graph.loss_nodes) {
      if (std::find(loss_node.input_tensor_ids.begin(), loss_node.input_tensor_ids.end(), tensor.id) !=
          loss_node.input_tensor_ids.end()) {
        MS_CHECK_RET_CODE(AddEdge(producer_iter->second, loss_node.id, node_map, &indegrees, &successors),
                          "add forward-to-loss schedule edge failed.");
      }
    }
  }

  // A phase barrier keeps loss execution after the complete forward pass, including forward nodes that do not feed
  // the selected loss. This preserves the public forward behavior while backward reachability remains loss-based.
  for (const auto &forward_node : training_graph.forward_refs) {
    for (const auto &loss_node : training_graph.loss_nodes) {
      MS_CHECK_RET_CODE(AddEdge(forward_node.id, loss_node.id, node_map, &indegrees, &successors),
                        "add forward phase barrier failed.");
    }
  }

  for (const auto &grad_tensor : training_graph.grad_tensors) {
    for (auto producer : grad_tensor.producers) {
      for (auto consumer : grad_tensor.consumers) {
        MS_CHECK_RET_CODE(AddEdge(producer, consumer, node_map, &indegrees, &successors),
                          "add gradient schedule edge failed.");
      }
    }
  }

  for (const auto &item : node_map) {
    const auto *node = item.second;
    for (auto predecessor : node->control_predecessors) {
      MS_CHECK_RET_CODE(AddEdge(predecessor, node->id, node_map, &indegrees, &successors),
                        "add training control dependency failed.");
    }
  }

  std::set<NodeOrderKey> ready;
  for (const auto &item : indegrees) {
    if (item.second == 0) {
      const auto *node = node_map.at(item.first);
      ready.emplace(NodeOrderKey{PhaseOrder(node->phase), node->id});
    }
  }

  while (!ready.empty()) {
    auto key = *ready.begin();
    ready.erase(ready.begin());
    const auto *node = node_map.at(key.node_id);
    const size_t step_index = schedule->steps.size();
    schedule->steps.emplace_back(TrainingExecutionStep{step_index, node->id, node->kind, node->phase});
    schedule->node_to_step.emplace(node->id, step_index);
    for (auto successor : successors.at(node->id)) {
      auto &indegree = indegrees.at(successor);
      MS_CHECK_TRUE_MSG(indegree > 0, RET_ERROR, "training schedule indegree underflow.");
      --indegree;
      if (indegree == 0) {
        const auto *successor_node = node_map.at(successor);
        ready.emplace(NodeOrderKey{PhaseOrder(successor_node->phase), successor_node->id});
      }
    }
  }

  if (!(schedule->steps.size() == node_map.size())) {
    MS_LOG(ERROR) << "training graph contains a schedule cycle or missing dependency: scheduled="
                  << schedule->steps.size() << ", nodes=" << node_map.size();
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
