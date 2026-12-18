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

#include "tools/converter/micro/coder/train/training_graph_memory_plan.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kTrainingMemoryAlignment = 8;

size_t AlignTrainingMemory(size_t size) {
  return (size + kTrainingMemoryAlignment - 1) / kTrainingMemoryAlignment * kTrainingMemoryAlignment;
}

bool UsesTrainingMemory(const TrainingMemoryObject &object) {
  return !(object.kind == TrainingMemoryObjectKind::kTrainWeight && !object.needs_weight_update_buffer);
}
}  // namespace

void TrainingGraphMemoryPlan::Clear() {
  schedule.Clear();
  objects.clear();
  forward_object_ids.clear();
  grad_object_ids.clear();
  scratch_object_ids.clear();
  reusable_graph_arena_bytes = 0;
  workspace_peak_bytes = 0;
  persistent_bytes = 0;
  total_bytes = 0;
  optimizer_state_offset = 0;
  optimizer_state_bytes = 0;
  train_weight_offset = 0;
  train_weight_bytes = 0;
}

const TrainingMemoryObject *TrainingGraphMemoryPlan::GetGradObject(GradTensorId grad_tensor_id) const {
  auto iter = grad_object_ids.find(grad_tensor_id);
  if (iter == grad_object_ids.end() || iter->second >= objects.size()) {
    return nullptr;
  }
  return &objects.at(iter->second);
}

const TrainingMemoryObject *TrainingGraphMemoryPlan::GetScratchObject(TrainNodeId node_id) const {
  auto iter = scratch_object_ids.find(node_id);
  if (iter == scratch_object_ids.end() || iter->second >= objects.size()) {
    return nullptr;
  }
  return &objects.at(iter->second);
}

const TrainingMemoryObject *TrainingGraphMemoryPlan::GetOptimizerStateObject(TrainTensorId tensor_id,
                                                                             OptimizerStateRole role) const {
  const auto matches = [tensor_id, role](const TrainingMemoryObject &object) {
    return object.kind == TrainingMemoryObjectKind::kOptimizerState && object.has_forward_tensor_id &&
           object.forward_tensor_id == tensor_id && object.optimizer_state_role == role;
  };
  auto iter = std::find_if(objects.begin(), objects.end(), matches);
  if (iter == objects.end() || std::find_if(std::next(iter), objects.end(), matches) != objects.end()) {
    return nullptr;
  }
  return &(*iter);
}

int TrainingGraphMemoryPlan::FinalizeLayout(size_t workspace_bytes, size_t weight_bytes) {
  workspace_peak_bytes = workspace_bytes;
  MS_CHECK_TRUE_MSG(workspace_peak_bytes <= std::numeric_limits<size_t>::max() - reusable_graph_arena_bytes, RET_ERROR,
                    "reusable graph arena and workspace size overflow.");
  const size_t persistent_base = AlignTrainingMemory(reusable_graph_arena_bytes + workspace_peak_bytes);
  size_t cursor = persistent_base;
  optimizer_state_offset = cursor;
  for (auto &object : objects) {
    if (object.kind != TrainingMemoryObjectKind::kOptimizerState) {
      continue;
    }
    cursor = AlignTrainingMemory(cursor);
    object.offset = cursor;
    MS_CHECK_TRUE_MSG(object.bytes <= std::numeric_limits<size_t>::max() - cursor, RET_ERROR,
                      "optimizer state layout size overflows.");
    cursor += AlignTrainingMemory(object.bytes);
  }
  optimizer_state_bytes = cursor - optimizer_state_offset;
  train_weight_offset = AlignTrainingMemory(cursor);
  train_weight_bytes = AlignTrainingMemory(weight_bytes);
  MS_CHECK_TRUE_MSG(train_weight_bytes <= std::numeric_limits<size_t>::max() - train_weight_offset, RET_ERROR,
                    "train-weight layout size overflows.");
  cursor = train_weight_offset + train_weight_bytes;

  // The allocator appends this span to the unaligned workspace, so include the padding before optimizer state.
  persistent_bytes = cursor - reusable_graph_arena_bytes - workspace_peak_bytes;
  total_bytes = cursor;
  return RET_OK;
}

int TrainingGraphMemoryPlan::BindTrainWeightOffsets(const std::map<Tensor *, size_t> &relative_offsets) {
  size_t bound_count = 0;
  for (auto &object : objects) {
    if (object.kind != TrainingMemoryObjectKind::kTrainWeight || !object.needs_weight_update_buffer) {
      continue;
    }
    if (!(object.forward_tensor != nullptr)) {
      MS_LOG(ERROR) << "train-weight object has no forward tensor: " << object.name;
      return RET_NULL_PTR;
    }
    auto iter = relative_offsets.find(object.forward_tensor);
    if (!(iter != relative_offsets.end())) {
      MS_LOG(ERROR) << "train-weight object has no canonical runtime offset: " << object.name;
      return RET_ERROR;
    }
    if (!(iter->second <= train_weight_bytes && object.bytes <= train_weight_bytes - iter->second)) {
      MS_LOG(ERROR) << "canonical train-weight offset exceeds train-weight buffer: " << object.name;
      return RET_ERROR;
    }
    object.offset = train_weight_offset + iter->second;
    ++bound_count;
  }
  if (!(bound_count == relative_offsets.size())) {
    MS_LOG(ERROR) << "canonical train-weight mapping contains a non-trainable tensor: mapped="
                  << relative_offsets.size() << ", bound=" << bound_count;
    return RET_ERROR;
  }
  return RET_OK;
}

int TrainingGraphMemoryPlan::Validate() const {
  for (const auto &item : scratch_object_ids) {
    MS_CHECK_TRUE_MSG(item.second < objects.size(), RET_ERROR, "scratch memory object id is out of range.");
    const auto &object = objects.at(item.second);
    MS_CHECK_TRUE_MSG(object.id == item.second && object.kind == TrainingMemoryObjectKind::kScratch, RET_ERROR,
                      "scratch memory mapping does not reference a scratch object.");
    MS_CHECK_TRUE_MSG(object.producers.size() == 1 && object.producers.front() == item.first &&
                        object.consumers.size() == 1 && object.consumers.front() == item.first,
                      RET_ERROR, "scratch memory mapping does not match its train node.");
    auto step_iter = schedule.node_to_step.find(item.first);
    MS_CHECK_TRUE_MSG(step_iter != schedule.node_to_step.end() && object.first_use == step_iter->second &&
                        object.last_use == step_iter->second,
                      RET_ERROR, "scratch memory lifetime does not match its scheduled train node.");
    MS_CHECK_TRUE_MSG(object.lifetime == TrainingMemoryLifetimeKind::kTemporary &&
                        object.data_type == kNumberTypeFloat32 && object.alignment == kDefaultTrainingMemoryAlignment,
                      RET_ERROR, "scratch memory object has invalid allocation properties.");
  }
  for (const auto &object : objects) {
    if (object.kind == TrainingMemoryObjectKind::kScratch) {
      MS_CHECK_TRUE_MSG(object.producers.size() == 1 && GetScratchObject(object.producers.front()) == &object,
                        RET_ERROR, "scratch memory object is missing a consistent node mapping.");
    }
    const bool is_optimizer_state = object.kind == TrainingMemoryObjectKind::kOptimizerState;
    MS_CHECK_TRUE_MSG(is_optimizer_state == (object.optimizer_state_role != OptimizerStateRole::kUnknown), RET_ERROR,
                      "optimizer state role does not match memory object kind.");
    if (is_optimizer_state) {
      MS_CHECK_TRUE_MSG(object.has_forward_tensor_id, RET_ERROR, "optimizer state object has no forward tensor id.");
      MS_CHECK_TRUE_MSG(GetOptimizerStateObject(object.forward_tensor_id, object.optimizer_state_role) != nullptr,
                        RET_ERROR, "optimizer state role is duplicated for a trainable tensor.");
    }
  }
  for (const auto &object : objects) {
    if (object.lifetime == TrainingMemoryLifetimeKind::kExternal || object.bytes == 0 || !UsesTrainingMemory(object)) {
      continue;
    }
    if (!(object.offset != kInvalidTrainingMemoryOffset)) {
      MS_LOG(ERROR) << "training memory object has no offset: " << object.name;
      return RET_ERROR;
    }
    if (!(object.alignment != 0 && object.offset % object.alignment == 0)) {
      MS_LOG(ERROR) << "training memory object offset is not aligned: " << object.name;
      return RET_ERROR;
    }
    if (!(object.bytes <= total_bytes && object.offset <= total_bytes - object.bytes)) {
      MS_LOG(ERROR) << "training memory object exceeds total arena: " << object.name;
      return RET_ERROR;
    }
  }
  for (size_t lhs_index = 0; lhs_index < objects.size(); ++lhs_index) {
    const auto &lhs = objects.at(lhs_index);
    if (lhs.lifetime == TrainingMemoryLifetimeKind::kExternal || lhs.bytes == 0 || !UsesTrainingMemory(lhs)) {
      continue;
    }
    for (size_t rhs_index = lhs_index + 1; rhs_index < objects.size(); ++rhs_index) {
      const auto &rhs = objects.at(rhs_index);
      if (rhs.lifetime == TrainingMemoryLifetimeKind::kExternal || rhs.bytes == 0 || !UsesTrainingMemory(rhs)) {
        continue;
      }
      const bool lifetime_overlaps = lhs.first_use <= rhs.last_use && rhs.first_use <= lhs.last_use;
      if (!lifetime_overlaps) {
        continue;
      }
      const bool address_overlaps = lhs.offset < rhs.offset + rhs.bytes && rhs.offset < lhs.offset + lhs.bytes;
      if (!(!address_overlaps)) {
        MS_LOG(ERROR) << "live training memory objects overlap: " << lhs.name << " and " << rhs.name;
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
