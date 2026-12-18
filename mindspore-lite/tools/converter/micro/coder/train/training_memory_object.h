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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_MEMORY_OBJECT_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_MEMORY_OBJECT_H_

#include <cstddef>
#include <string>
#include <vector>

#include "src/tensor.h"
#include "tools/converter/micro/coder/train/training_graph_types.h"

namespace mindspore::lite::micro {
using TrainingMemoryObjectId = size_t;
constexpr size_t kInvalidTrainingMemoryOffset = static_cast<size_t>(-1);
constexpr size_t kDefaultTrainingMemoryAlignment = 8;

enum class TrainingMemoryObjectKind {
  kForwardActivation = 0,
  kLossOutput = 1,
  kActivationGrad = 2,
  kPendingGrad = 3,
  kAccumulatedActivationGrad = 4,
  kParameterGrad = 5,
  kAccumulatedParameterGrad = 6,
  kScratch = 7,
  kOptimizerState = 8,
  kTrainWeight = 9,
  kUnknown = 99,
};

enum class TrainingMemoryLifetimeKind {
  kExternal = 0,
  kTemporary = 1,
  kStepPersistent = 2,
  kModelPersistent = 3,
  kUnknown = 99,
};

enum class OptimizerStateRole {
  kMomentum = 0,
  kAdamFirstMoment = 1,
  kAdamSecondMoment = 2,
  kAdamStep = 3,
  kUnknown = 99,
};

struct TrainingMemoryObject {
  TrainingMemoryObjectId id{0};
  std::string name;
  TrainingMemoryObjectKind kind{TrainingMemoryObjectKind::kUnknown};
  TrainingMemoryLifetimeKind lifetime{TrainingMemoryLifetimeKind::kUnknown};
  OptimizerStateRole optimizer_state_role{OptimizerStateRole::kUnknown};
  TypeId data_type{kTypeUnknown};
  size_t bytes{0};
  size_t alignment{kDefaultTrainingMemoryAlignment};
  size_t offset{kInvalidTrainingMemoryOffset};
  size_t first_use{0};
  size_t last_use{0};
  bool has_forward_tensor_id{false};
  TrainTensorId forward_tensor_id{0};
  // Only kTrainWeight objects with this flag allocate optimizer state.
  bool needs_optimizer_state{false};
  // Only kTrainWeight objects with this flag occupy the canonical weight update buffer.
  bool needs_weight_update_buffer{false};
  bool has_grad_tensor_id{false};
  GradTensorId grad_tensor_id{kInvalidGradTensorId};
  Tensor *forward_tensor{nullptr};
  std::vector<TrainNodeId> producers;
  std::vector<TrainNodeId> consumers;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_MEMORY_OBJECT_H_
