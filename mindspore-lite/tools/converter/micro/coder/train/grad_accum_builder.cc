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

#include "tools/converter/micro/coder/train/grad_accum_builder.h"
#include <string>
#include <utility>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
TrainNodeId NextTrainNodeId(const TrainingGraph &graph) {
  return graph.forward_refs.size() + graph.loss_nodes.size() + graph.backward_nodes.size() +
         graph.grad_accum_nodes.size() + graph.optimizer_nodes.size();
}
}  // namespace

int GradAccumBuilder::AddContribution(TrainTensorId tensor_id, GradTensorId grad_id, TrainingGraph *graph) const {
  MS_CHECK_TRUE_MSG(graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(tensor_id < graph->forward_tensors.size(), RET_ERROR, "forward tensor id is out of range.");
  MS_CHECK_TRUE_MSG(grad_id < graph->grad_tensors.size(), RET_ERROR, "gradient contribution id is out of range.");
  auto slot_iter = graph->grad_slots.find(tensor_id);
  MS_CHECK_TRUE_MSG(slot_iter != graph->grad_slots.end(), RET_ERROR, "gradient slot does not exist.");
  auto &slot = slot_iter->second;
  if (slot.received_source_count >= slot.expected_source_count) {
    MS_LOG(ERROR) << "gradient contribution count exceeds expected sources: tensor_id=" << tensor_id
                  << ", expected=" << slot.expected_source_count << ", received=" << (slot.received_source_count + 1);
    return RET_ERROR;
  }
  auto &grad = graph->grad_tensors.at(grad_id);
  if (slot.expected_source_count > 1) {
    grad.role = GradTensorRole::kPendingGrad;
    grad.name =
      graph->forward_tensors.at(tensor_id).name + "_pending_grad_" + std::to_string(slot.contribution_grad_ids.size());
  }
  slot.contribution_grad_ids.emplace_back(grad_id);
  ++slot.received_source_count;
  slot.requires_accumulation = slot.expected_source_count > 1;
  graph->pending_grads[tensor_id] = slot.contribution_grad_ids;
  return RET_OK;
}

int GradAccumBuilder::ResolveGradient(TrainTensorId tensor_id, TrainingGraph *graph,
                                      GradTensorId *resolved_grad_id) const {
  MS_CHECK_TRUE_MSG(graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(resolved_grad_id != nullptr, RET_NULL_PTR, "resolved grad id is nullptr.");
  MS_CHECK_TRUE_MSG(tensor_id < graph->forward_tensors.size(), RET_ERROR, "forward tensor id is out of range.");
  auto slot_iter = graph->grad_slots.find(tensor_id);
  MS_CHECK_TRUE_MSG(slot_iter != graph->grad_slots.end(), RET_ERROR, "gradient slot does not exist.");
  auto &slot = slot_iter->second;
  if (slot.resolved) {
    *resolved_grad_id = slot.resolved_grad_id;
    return RET_OK;
  }
  if (slot.received_source_count != slot.expected_source_count || slot.received_source_count == 0) {
    MS_LOG(ERROR) << "gradient is not ready: tensor_id=" << tensor_id << ", expected=" << slot.expected_source_count
                  << ", received=" << slot.received_source_count;
    return RET_ERROR;
  }
  if (slot.received_source_count == 1) {
    slot.resolved_grad_id = slot.contribution_grad_ids.front();
    slot.resolved = true;
    graph->grad_map[tensor_id] = slot.resolved_grad_id;
    graph->pending_grads.erase(tensor_id);
    *resolved_grad_id = slot.resolved_grad_id;
    return RET_OK;
  }

  const auto &forward_tensor = graph->forward_tensors.at(tensor_id);
  MS_CHECK_TRUE_MSG(forward_tensor.tensor != nullptr, RET_NULL_PTR,
                    "gradient accumulation target forward tensor is nullptr.");
  const auto &target_shape = forward_tensor.tensor->shape();
  for (auto contribution_id : slot.contribution_grad_ids) {
    if (!(contribution_id < graph->grad_tensors.size())) {
      MS_LOG(ERROR) << "gradient accumulation contribution id is out of range: " << contribution_id;
      return RET_ERROR;
    }
    const auto &contribution = graph->grad_tensors.at(contribution_id);
    if (!(contribution.data_type == kNumberTypeFloat32)) {
      MS_LOG(ERROR) << "gradient accumulation only supports FP32 contributions: " << contribution.name;
      return RET_NOT_SUPPORT;
    }
    if (!(contribution.shape == target_shape)) {
      MS_LOG(ERROR) << "gradient accumulation contribution shape does not match target: " << contribution.name;
      return RET_ERROR;
    }
  }

  GradTensor accumulated_grad;
  accumulated_grad.id = graph->grad_tensors.size();
  accumulated_grad.forward_tensor_id = tensor_id;
  accumulated_grad.role = forward_tensor.is_active_train_weight ? GradTensorRole::kAccumulatedParameterGrad
                                                                : GradTensorRole::kAccumulatedActivationGrad;
  accumulated_grad.name = forward_tensor.name + "_accumulated_grad";
  accumulated_grad.forward_tensor = forward_tensor.tensor;
  accumulated_grad.data_type = kNumberTypeFloat32;
  accumulated_grad.shape = target_shape;

  TrainNode accum_node;
  accum_node.id = NextTrainNodeId(*graph);
  accum_node.kind = TrainNodeKind::kGradAccum;
  accum_node.phase = TrainExecutionPhase::kBackward;
  accum_node.name = forward_tensor.name + "_grad_accum";
  accum_node.input_tensor_ids.emplace_back(tensor_id);
  accum_node.input_grad_ids = slot.contribution_grad_ids;
  accum_node.output_grad_ids.emplace_back(accumulated_grad.id);
  for (auto contribution_id : slot.contribution_grad_ids) {
    graph->grad_tensors.at(contribution_id).consumers.emplace_back(accum_node.id);
  }
  accumulated_grad.producers.emplace_back(accum_node.id);

  slot.resolved_grad_id = accumulated_grad.id;
  slot.resolved = true;
  graph->grad_map[tensor_id] = accumulated_grad.id;
  graph->pending_grads.erase(tensor_id);
  graph->grad_tensors.emplace_back(std::move(accumulated_grad));
  graph->grad_accum_nodes.emplace_back(std::move(accum_node));
  *resolved_grad_id = slot.resolved_grad_id;
  return RET_OK;
}
}  // namespace mindspore::lite::micro
