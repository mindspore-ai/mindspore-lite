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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_MEMORY_PLAN_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_MEMORY_PLAN_H_

#include <map>
#include <vector>
#include "tools/converter/micro/coder/train/training_execution_schedule.h"
#include "tools/converter/micro/coder/train/training_memory_object.h"

namespace mindspore::lite::micro {
class TrainingGraphMemoryPlan {
 public:
  void Clear();
  const TrainingMemoryObject *GetGradObject(GradTensorId grad_tensor_id) const;
  const TrainingMemoryObject *GetScratchObject(TrainNodeId node_id) const;
  const TrainingMemoryObject *GetOptimizerStateObject(TrainTensorId tensor_id, OptimizerStateRole role) const;
  int FinalizeLayout(size_t workspace_bytes, size_t train_weight_bytes);
  int BindTrainWeightOffsets(const std::map<Tensor *, size_t> &relative_offsets);
  int Validate() const;

  TrainingExecutionSchedule schedule;
  std::vector<TrainingMemoryObject> objects;
  std::map<TrainTensorId, TrainingMemoryObjectId> forward_object_ids;
  std::map<GradTensorId, TrainingMemoryObjectId> grad_object_ids;
  std::map<TrainNodeId, TrainingMemoryObjectId> scratch_object_ids;
  size_t reusable_graph_arena_bytes{0};
  size_t workspace_peak_bytes{0};
  size_t persistent_bytes{0};
  size_t total_bytes{0};
  size_t optimizer_state_offset{0};
  size_t optimizer_state_bytes{0};
  size_t train_weight_offset{0};
  size_t train_weight_bytes{0};
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_MEMORY_PLAN_H_
