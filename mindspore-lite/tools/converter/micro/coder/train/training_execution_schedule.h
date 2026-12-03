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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_EXECUTION_SCHEDULE_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_EXECUTION_SCHEDULE_H_

#include <map>
#include <vector>
#include "tools/converter/micro/coder/train/training_graph_types.h"

namespace mindspore::lite::micro {
struct TrainingExecutionStep {
  size_t index{0};
  TrainNodeId node_id{kInvalidTrainNodeId};
  TrainNodeKind kind{TrainNodeKind::kUnknown};
  TrainExecutionPhase phase{TrainExecutionPhase::kUnknown};
};

struct TrainingExecutionSchedule {
  void Clear();

  std::vector<TrainingExecutionStep> steps;
  std::map<TrainNodeId, size_t> node_to_step;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_EXECUTION_SCHEDULE_H_
