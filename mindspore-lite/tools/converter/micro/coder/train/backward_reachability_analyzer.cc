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

#include "tools/converter/micro/coder/train/backward_reachability_analyzer.h"
#include <set>
#include <utility>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
int BackwardReachabilityAnalyzer::Analyze(TrainTensorId loss_input_tensor_id, const GradRuleEvaluator &evaluator,
                                          TrainingGraph *training_graph, AnalyzedGradRules *analyzed_rules) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(static_cast<bool>(evaluator), RET_NULL_PTR, "grad rule evaluator is empty.");
  MS_CHECK_TRUE_MSG(analyzed_rules != nullptr, RET_NULL_PTR, "analyzed grad rules is nullptr.");
  training_graph->active_forward_nodes.clear();
  training_graph->active_forward_tensors.clear();
  analyzed_rules->clear();
  return VisitTensor(loss_input_tensor_id, evaluator, training_graph, analyzed_rules);
}

int BackwardReachabilityAnalyzer::VisitTensor(TrainTensorId tensor_id, const GradRuleEvaluator &evaluator,
                                              TrainingGraph *training_graph, AnalyzedGradRules *analyzed_rules) const {
  MS_CHECK_TRUE_MSG(tensor_id < training_graph->forward_tensors.size(), RET_ERROR,
                    "backward reachability tensor id is out of range.");
  if (!training_graph->active_forward_tensors.emplace(tensor_id).second) {
    return RET_OK;
  }
  const auto &tensor = training_graph->forward_tensors.at(tensor_id);
  if (tensor.producer == kInvalidTrainNodeId) {
    return RET_OK;
  }
  MS_CHECK_TRUE_MSG(tensor.producer < training_graph->forward_nodes.size(), RET_ERROR,
                    "backward reachability producer id is out of range.");
  const auto &producer = training_graph->forward_nodes.at(tensor.producer);
  auto rule_iter = analyzed_rules->find(tensor.producer);
  if (rule_iter == analyzed_rules->end()) {
    GradRuleResult result;
    MS_CHECK_RET_CODE(evaluator(producer, &result), "evaluate grad rule failed: " << producer.name);
    rule_iter = analyzed_rules->emplace(tensor.producer, std::move(result)).first;
  }
  std::set<size_t> gradient_input_indices(rule_iter->second.differentiable_input_indices.begin(),
                                          rule_iter->second.differentiable_input_indices.end());
  gradient_input_indices.insert(rule_iter->second.trainable_input_indices.begin(),
                                rule_iter->second.trainable_input_indices.end());
  if (gradient_input_indices.empty()) {
    return RET_OK;
  }
  training_graph->active_forward_nodes.emplace(tensor.producer);
  for (auto input_index : gradient_input_indices) {
    MS_CHECK_RET_CODE(VisitTensor(producer.inputs.at(input_index), evaluator, training_graph, analyzed_rules),
                      "visit backward input tensor failed.");
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
