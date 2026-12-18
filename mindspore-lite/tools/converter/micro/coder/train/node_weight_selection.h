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

#ifndef TOOLS_CONVERTER_MICRO_CODER_TRAIN_NODE_WEIGHT_SELECTION_H
#define TOOLS_CONVERTER_MICRO_CODER_TRAIN_NODE_WEIGHT_SELECTION_H

#include <cstddef>
#include <string>
#include <vector>

#include "tools/converter/micro/coder/train/backward_reachability_analyzer.h"
#include "tools/converter/micro/coder/train/training_graph.h"

namespace mindspore::lite::micro {
WeightFrozenPolicy GetForwardNodeWeightFrozenPolicy(const std::string &node_name);
int MarkTrainableWeightFrozenPolicy(const ForwardNode &forward_node, const std::vector<size_t> &trainable_input_indices,
                                    WeightFrozenPolicy weight_frozen_policy, TrainingGraph *training_graph);
int ValidateNodeWeightSelectionConfig(const TrainingGraph &training_graph, const AnalyzedGradRules &analyzed_rules);
}  // namespace mindspore::lite::micro

#endif  // TOOLS_CONVERTER_MICRO_CODER_TRAIN_NODE_WEIGHT_SELECTION_H
