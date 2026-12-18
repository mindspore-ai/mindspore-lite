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

#include "tools/converter/micro/coder/train/training_memory_analyzer.h"

#include <numeric>
#include <algorithm>
#include <limits>
#include <set>
#include <string>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kTrainingMemoryAlignment = 8;
constexpr size_t kFp32Alignment = 4;

int TensorBytes(const Tensor *tensor, size_t *bytes) {
  MS_CHECK_TRUE_MSG(tensor != nullptr, RET_NULL_PTR, "training memory tensor is nullptr.");
  MS_CHECK_TRUE_MSG(bytes != nullptr, RET_NULL_PTR, "training memory byte output is nullptr.");
  const auto &shape = tensor->shape();
  if (std::any_of(shape.begin(), shape.end(), [](int dim) { return dim < 0; })) {
    MS_LOG(ERROR) << "dynamic or unresolved training tensor shape is not supported: " << tensor->tensor_name();
    return RET_NOT_SUPPORT;
  }
  *bytes = tensor->Size();
  if (!(*bytes > 0)) {
    MS_LOG(ERROR) << "zero-sized training tensor is not supported: " << tensor->tensor_name();
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int TypeBytes(TypeId data_type, size_t *bytes) {
  MS_CHECK_TRUE_MSG(bytes != nullptr, RET_NULL_PTR, "training memory type byte output is nullptr.");
  switch (data_type) {
    case kNumberTypeFloat:
    case kNumberTypeFloat32:
    case kNumberTypeInt32:
      *bytes = sizeof(float);
      return RET_OK;
    case kNumberTypeInt8:
    case kNumberTypeUInt8:
      *bytes = sizeof(int8_t);
      return RET_OK;
    default:
      MS_LOG(ERROR) << "unsupported training memory dtype: " << data_type;
      return RET_NOT_SUPPORT;
  }
}

int GradTensorBytes(const GradTensor &grad, size_t *bytes) {
  MS_CHECK_TRUE_MSG(bytes != nullptr, RET_NULL_PTR, "gradient byte output is nullptr.");
  size_t elements = 1;
  for (auto dim : grad.shape) {
    if (!(dim >= 0)) {
      MS_LOG(ERROR) << "dynamic or unresolved gradient shape is not supported: " << grad.name;
      return RET_NOT_SUPPORT;
    }
    const auto size_dim = static_cast<size_t>(dim);
    if (!(size_dim == 0 || elements <= std::numeric_limits<size_t>::max() / size_dim)) {
      MS_LOG(ERROR) << "gradient element count overflows: " << grad.name;
      return RET_ERROR;
    }
    elements *= size_dim;
  }
  if (!(elements > 0)) {
    MS_LOG(ERROR) << "zero-sized gradient is not supported: " << grad.name;
    return RET_NOT_SUPPORT;
  }
  size_t type_bytes = 0;
  MS_CHECK_RET_CODE(TypeBytes(grad.data_type, &type_bytes), "get gradient dtype size failed: " << grad.name);
  if (!(elements <= std::numeric_limits<size_t>::max() / type_bytes)) {
    MS_LOG(ERROR) << "gradient byte count overflows: " << grad.name;
    return RET_ERROR;
  }
  *bytes = elements * type_bytes;
  return RET_OK;
}

TrainingMemoryObjectKind GradObjectKind(GradTensorRole role) {
  switch (role) {
    case GradTensorRole::kLossSeed:
    case GradTensorRole::kActivationGrad:
      return TrainingMemoryObjectKind::kActivationGrad;
    case GradTensorRole::kPendingGrad:
      return TrainingMemoryObjectKind::kPendingGrad;
    case GradTensorRole::kAccumulatedGrad:
    case GradTensorRole::kAccumulatedActivationGrad:
      return TrainingMemoryObjectKind::kAccumulatedActivationGrad;
    case GradTensorRole::kParameterGrad:
      return TrainingMemoryObjectKind::kParameterGrad;
    case GradTensorRole::kAccumulatedParameterGrad:
      return TrainingMemoryObjectKind::kAccumulatedParameterGrad;
    default:
      return TrainingMemoryObjectKind::kUnknown;
  }
}

bool IsParameterGrad(TrainingMemoryObjectKind kind) {
  return kind == TrainingMemoryObjectKind::kParameterGrad ||
         kind == TrainingMemoryObjectKind::kAccumulatedParameterGrad;
}

int StepOf(TrainNodeId node_id, const TrainingExecutionSchedule &schedule, size_t *step) {
  MS_CHECK_TRUE_MSG(step != nullptr, RET_NULL_PTR, "training execution step output is nullptr.");
  auto iter = schedule.node_to_step.find(node_id);
  if (!(iter != schedule.node_to_step.end())) {
    MS_LOG(ERROR) << "training memory node is absent from execution schedule: " << node_id;
    return RET_ERROR;
  }
  *step = iter->second;
  return RET_OK;
}

void AddUniqueNode(TrainNodeId node_id, std::vector<TrainNodeId> *nodes) {
  if (nodes != nullptr && std::find(nodes->begin(), nodes->end(), node_id) == nodes->end()) {
    nodes->emplace_back(node_id);
  }
}
}  // namespace

int TrainingMemoryAnalyzer::Analyze(const TrainingGraph &training_graph, const TrainingExecutionSchedule &schedule,
                                    const std::vector<Tensor *> &loss_outputs,
                                    TrainingGraphMemoryPlan *memory_plan) const {
  MS_CHECK_TRUE_MSG(memory_plan != nullptr, RET_NULL_PTR, "training graph memory plan is nullptr.");
  memory_plan->Clear();
  memory_plan->schedule = schedule;
  MS_CHECK_TRUE_MSG(!schedule.steps.empty(), RET_ERROR, "training execution schedule is empty.");
  const size_t final_step = schedule.steps.size() - 1;

  std::map<TrainNodeId, TrainNodeId> forward_ref_ids;
  for (const auto &node : training_graph.forward_refs) {
    forward_ref_ids.emplace(node.forward_node_id, node.id);
  }

  for (const auto &tensor : training_graph.forward_tensors) {
    if (tensor.is_const && !tensor.is_active_train_weight) {
      continue;
    }
    TrainingMemoryObject object;
    object.id = memory_plan->objects.size();
    object.name = tensor.name;
    object.alignment = kTrainingMemoryAlignment;
    object.has_forward_tensor_id = true;
    object.forward_tensor_id = tensor.id;
    object.forward_tensor = tensor.tensor;
    object.data_type = tensor.tensor == nullptr ? kTypeUnknown : tensor.tensor->data_type();
    MS_CHECK_RET_CODE(TensorBytes(tensor.tensor, &object.bytes), "calculate forward tensor bytes failed.");

    if (tensor.is_graph_input) {
      object.kind = TrainingMemoryObjectKind::kForwardActivation;
      object.lifetime = TrainingMemoryLifetimeKind::kExternal;
    } else if (tensor.is_active_train_weight) {
      object.kind = TrainingMemoryObjectKind::kTrainWeight;
      object.lifetime = TrainingMemoryLifetimeKind::kModelPersistent;
      object.alignment = kFp32Alignment;
      object.needs_weight_update_buffer = tensor.weight_frozen_policy != WeightFrozenPolicy::kFrozen;
      object.needs_optimizer_state = object.needs_weight_update_buffer;
    } else {
      object.kind = TrainingMemoryObjectKind::kForwardActivation;
      object.lifetime = TrainingMemoryLifetimeKind::kTemporary;
    }

    size_t first_use = final_step;
    size_t last_use = 0;
    bool has_use = false;
    if (tensor.producer != kInvalidTrainNodeId) {
      auto producer_iter = forward_ref_ids.find(tensor.producer);
      if (!(producer_iter != forward_ref_ids.end())) {
        MS_LOG(ERROR) << "forward memory producer reference does not exist: tensor_id=" << tensor.id;
        return RET_ERROR;
      }
      size_t producer_step = 0;
      MS_CHECK_RET_CODE(StepOf(producer_iter->second, schedule, &producer_step),
                        "find forward memory producer step failed.");
      object.producers.emplace_back(producer_iter->second);
      first_use = producer_step;
      last_use = producer_step;
      has_use = true;
    }
    for (auto consumer_id : tensor.consumers) {
      auto consumer_iter = forward_ref_ids.find(consumer_id);
      if (!(consumer_iter != forward_ref_ids.end())) {
        MS_LOG(ERROR) << "forward memory consumer reference does not exist: tensor_id=" << tensor.id;
        return RET_ERROR;
      }
      size_t consumer_step = 0;
      MS_CHECK_RET_CODE(StepOf(consumer_iter->second, schedule, &consumer_step),
                        "find forward memory consumer step failed.");
      AddUniqueNode(consumer_iter->second, &object.consumers);
      first_use = std::min(first_use, consumer_step);
      last_use = std::max(last_use, consumer_step);
      has_use = true;
    }
    for (const auto &loss_node : training_graph.loss_nodes) {
      if (std::find(loss_node.input_tensor_ids.begin(), loss_node.input_tensor_ids.end(), tensor.id) ==
          loss_node.input_tensor_ids.end()) {
        continue;
      }
      size_t loss_step = 0;
      MS_CHECK_RET_CODE(StepOf(loss_node.id, schedule, &loss_step), "find loss tensor consumer step failed.");
      AddUniqueNode(loss_node.id, &object.consumers);
      first_use = std::min(first_use, loss_step);
      last_use = std::max(last_use, loss_step);
      has_use = true;
    }
    for (const auto &backward_node : training_graph.backward_nodes) {
      if (std::find(backward_node.required_forward_tensor_ids.begin(), backward_node.required_forward_tensor_ids.end(),
                    tensor.id) == backward_node.required_forward_tensor_ids.end()) {
        continue;
      }
      size_t backward_step = 0;
      MS_CHECK_RET_CODE(StepOf(backward_node.id, schedule, &backward_step),
                        "find retained activation consumer step failed.");
      AddUniqueNode(backward_node.id, &object.consumers);
      first_use = std::min(first_use, backward_step);
      last_use = std::max(last_use, backward_step);
      has_use = true;
    }
    if (!has_use) {
      first_use = 0;
      last_use = 0;
    }
    if (object.lifetime == TrainingMemoryLifetimeKind::kModelPersistent) {
      first_use = 0;
      last_use = final_step;
    }
    // RunStep copies graph outputs after backward and optimizer execution.
    // Keep their forward values alive until then instead of allowing gradient
    // buffers to reuse the same arena range.
    if (tensor.is_graph_output) {
      last_use = final_step;
    }
    object.first_use = first_use;
    object.last_use = last_use;
    memory_plan->forward_object_ids.emplace(tensor.id, object.id);
    memory_plan->objects.emplace_back(std::move(object));
  }

  const size_t backward_end =
    std::accumulate(schedule.steps.begin(), schedule.steps.end(), size_t{0}, [](size_t end, const auto &step) {
      return step.phase == TrainExecutionPhase::kBackward ? std::max(end, step.index) : end;
    });
  for (const auto &grad : training_graph.grad_tensors) {
    if (!(grad.data_type == kNumberTypeFloat32 || grad.data_type == kNumberTypeFloat)) {
      MS_LOG(ERROR) << "training gradient has unsupported dtype: " << grad.name;
      return RET_NOT_SUPPORT;
    }
    TrainingMemoryObject object;
    object.id = memory_plan->objects.size();
    object.name = grad.name;
    object.kind = GradObjectKind(grad.role);
    if (!(object.kind != TrainingMemoryObjectKind::kUnknown)) {
      MS_LOG(ERROR) << "training gradient has unsupported role: " << grad.name;
      return RET_NOT_SUPPORT;
    }
    object.lifetime = IsParameterGrad(object.kind) ? TrainingMemoryLifetimeKind::kStepPersistent
                                                   : TrainingMemoryLifetimeKind::kTemporary;
    object.alignment = kTrainingMemoryAlignment;
    object.has_forward_tensor_id = true;
    object.forward_tensor_id = grad.forward_tensor_id;
    object.has_grad_tensor_id = true;
    object.grad_tensor_id = grad.id;
    object.forward_tensor = grad.forward_tensor;
    object.data_type = grad.data_type;
    MS_CHECK_RET_CODE(GradTensorBytes(grad, &object.bytes), "calculate gradient tensor bytes failed.");
    object.producers = grad.producers;
    object.consumers = grad.consumers;

    if (!(!grad.producers.empty())) {
      MS_LOG(ERROR) << "gradient tensor has no producer: " << grad.name;
      return RET_ERROR;
    }
    size_t first_use = final_step;
    size_t last_use = 0;
    for (auto producer : grad.producers) {
      size_t producer_step = 0;
      MS_CHECK_RET_CODE(StepOf(producer, schedule, &producer_step), "find gradient producer step failed.");
      first_use = std::min(first_use, producer_step);
      last_use = std::max(last_use, producer_step);
    }
    for (auto consumer : grad.consumers) {
      size_t consumer_step = 0;
      MS_CHECK_RET_CODE(StepOf(consumer, schedule, &consumer_step), "find gradient consumer step failed.");
      last_use = std::max(last_use, consumer_step);
    }
    if (grad.consumers.empty() || IsParameterGrad(object.kind)) {
      last_use = std::max(last_use, backward_end);
    }
    object.first_use = first_use;
    object.last_use = last_use;
    memory_plan->grad_object_ids.emplace(grad.id, object.id);
    memory_plan->objects.emplace_back(std::move(object));
  }

  MS_CHECK_TRUE_MSG(training_graph.loss_nodes.size() == 1, RET_ERROR,
                    "training memory analysis requires exactly one loss node.");
  const auto loss_node_id = training_graph.loss_nodes.front().id;
  size_t loss_step = 0;
  MS_CHECK_RET_CODE(StepOf(loss_node_id, schedule, &loss_step), "find loss output producer step failed.");
  for (size_t index = 0; index < loss_outputs.size(); ++index) {
    auto *loss_output = loss_outputs.at(index);
    TrainingMemoryObject object;
    object.id = memory_plan->objects.size();
    object.name = loss_output == nullptr || loss_output->tensor_name().empty() ? "loss_output_" + std::to_string(index)
                                                                               : loss_output->tensor_name();
    object.kind = TrainingMemoryObjectKind::kLossOutput;
    object.lifetime = TrainingMemoryLifetimeKind::kTemporary;
    object.alignment = kTrainingMemoryAlignment;
    object.forward_tensor = loss_output;
    object.data_type = loss_output == nullptr ? kTypeUnknown : loss_output->data_type();
    object.producers.emplace_back(loss_node_id);
    MS_CHECK_RET_CODE(TensorBytes(loss_output, &object.bytes), "calculate loss output bytes failed.");
    object.first_use = loss_step;
    object.last_use = final_step;
    memory_plan->objects.emplace_back(std::move(object));
  }

  const auto optimizer = Configurator::GetInstance()->train_param().optimizer;
  std::vector<TrainingMemoryObject> optimizer_objects;
  const auto add_optimizer_state = [&memory_plan, &optimizer_objects, final_step](
                                     const TrainingMemoryObject &weight, const std::string &suffix,
                                     OptimizerStateRole role, size_t bytes) {
    TrainingMemoryObject state;
    state.id = memory_plan->objects.size() + optimizer_objects.size();
    state.name = weight.name + suffix;
    state.kind = TrainingMemoryObjectKind::kOptimizerState;
    state.lifetime = TrainingMemoryLifetimeKind::kModelPersistent;
    state.optimizer_state_role = role;
    state.data_type = kNumberTypeFloat32;
    state.bytes = bytes;
    state.alignment = weight.alignment;
    state.first_use = 0;
    state.last_use = final_step;
    state.has_forward_tensor_id = weight.has_forward_tensor_id;
    state.forward_tensor_id = weight.forward_tensor_id;
    optimizer_objects.emplace_back(std::move(state));
  };
  for (const auto &object : memory_plan->objects) {
    if (object.kind != TrainingMemoryObjectKind::kTrainWeight || !object.needs_optimizer_state) {
      continue;
    }
    const auto *weight = object.forward_tensor;
    MS_CHECK_TRUE_MSG(weight != nullptr, RET_NULL_PTR, "optimizer weight tensor is nullptr.");
    if (!(weight->ElementsNum() > 0)) {
      MS_LOG(ERROR) << "optimizer weight must be static and non-empty: " << object.name;
      return RET_NOT_SUPPORT;
    }
    const auto elements = static_cast<size_t>(weight->ElementsNum());
    if (!(elements <= std::numeric_limits<size_t>::max() / sizeof(float))) {
      MS_LOG(ERROR) << "optimizer state byte count overflows: " << object.name;
      return RET_ERROR;
    }
    const size_t tensor_state_bytes = elements * sizeof(float);
    if (optimizer == OptimizerType::kSgdWithMomentum) {
      add_optimizer_state(object, "_momentum", OptimizerStateRole::kMomentum, tensor_state_bytes);
    } else if (optimizer == OptimizerType::kAdam) {
      add_optimizer_state(object, "_adam_m", OptimizerStateRole::kAdamFirstMoment, tensor_state_bytes);
      add_optimizer_state(object, "_adam_v", OptimizerStateRole::kAdamSecondMoment, tensor_state_bytes);
      add_optimizer_state(object, "_adam_step", OptimizerStateRole::kAdamStep, sizeof(float));
    } else {
      MS_LOG(ERROR) << "unsupported optimizer state allocation: " << static_cast<int>(optimizer);
      return RET_NOT_SUPPORT;
    }
  }
  memory_plan->objects.insert(memory_plan->objects.end(), optimizer_objects.begin(), optimizer_objects.end());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
