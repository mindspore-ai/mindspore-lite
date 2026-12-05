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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_TYPES_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_TYPES_H_

#include <cstddef>

namespace mindspore::lite::micro {
using TrainNodeId = size_t;
using TrainTensorId = size_t;
using GradTensorId = size_t;
constexpr TrainNodeId kInvalidTrainNodeId = static_cast<TrainNodeId>(-1);
constexpr GradTensorId kInvalidGradTensorId = static_cast<GradTensorId>(-1);

enum class TrainNodeKind {
  kForwardRef = 0,
  kLoss = 1,
  kBackward = 2,
  kGradAccum = 3,
  kOptimizer = 4,
  kWeightRepack = 5,
  kUnknown = 99,
};

enum class TrainExecutionPhase {
  kForward = 0,
  kLoss = 1,
  kBackward = 2,
  kOptimizer = 3,
  kUnknown = 99,
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_TYPES_H_
