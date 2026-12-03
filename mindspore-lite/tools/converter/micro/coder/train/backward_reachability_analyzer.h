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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_BACKWARD_REACHABILITY_ANALYZER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_BACKWARD_REACHABILITY_ANALYZER_H_

#include <functional>
#include <map>
#include "tools/converter/micro/coder/train/grad_rule.h"
#include "tools/converter/micro/coder/train/training_graph.h"

namespace mindspore::lite::micro {
using GradRuleEvaluator = std::function<int(const ForwardNode &, GradRuleResult *)>;
using AnalyzedGradRules = std::map<TrainNodeId, GradRuleResult>;

class BackwardReachabilityAnalyzer {
 public:
  int Analyze(TrainTensorId loss_input_tensor_id, const GradRuleEvaluator &evaluator, TrainingGraph *training_graph,
              AnalyzedGradRules *analyzed_rules) const;

 private:
  int VisitTensor(TrainTensorId tensor_id, const GradRuleEvaluator &evaluator, TrainingGraph *training_graph,
                  AnalyzedGradRules *analyzed_rules) const;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_BACKWARD_REACHABILITY_ANALYZER_H_
