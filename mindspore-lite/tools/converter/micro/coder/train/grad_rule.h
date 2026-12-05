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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_GRAD_RULE_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_GRAD_RULE_H_

#include <cstddef>
#include <vector>
#include "tools/converter/micro/coder/train/training_graph.h"

namespace mindspore::lite::micro {
struct GradRuleContext {
  const ForwardNode *forward_node{nullptr};
  const TrainingGraph *training_graph{nullptr};
  std::vector<GradTensorId> output_grad_ids;
};

struct GradRuleResult {
  // Gradient edges. Only these input positions participate in backward
  // reachability and receive GradTensors.
  std::vector<size_t> differentiable_input_indices;
  std::vector<size_t> trainable_input_indices;
  // Forward values needed by a backward coder. Retention is not a gradient
  // edge and must not extend backward reachability.
  std::vector<size_t> retained_input_indices;
  std::vector<size_t> retained_output_indices;
};

// A missing rule means that an operator reached by gradient analysis is
// unsupported. A registered rule with four empty index sets is an explicit
// non-differentiable boundary. Such a rule needs no TrainNodeCoder and may not
// retain forward values. Rules must return the same index sets when evaluated
// during analysis (without output_grad_ids) and backward construction.
class GradRule {
 public:
  virtual ~GradRule() = default;
  virtual int Build(const GradRuleContext &context, GradRuleResult *result) const = 0;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_GRAD_RULE_H_
