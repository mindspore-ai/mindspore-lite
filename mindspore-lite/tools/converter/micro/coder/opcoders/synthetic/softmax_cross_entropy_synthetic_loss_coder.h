/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SYNTHETIC_SOFTMAX_CROSS_ENTROPY_SYNTHETIC_LOSS_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SYNTHETIC_SOFTMAX_CROSS_ENTROPY_SYNTHETIC_LOSS_CODER_H_

#include <vector>
#include "tools/converter/micro/coder/opcoders/synthetic/synthetic_loss_base_coder.h"

namespace mindspore::lite::micro {
class SoftmaxCrossEntropySyntheticLossCoder final : public SyntheticLossBaseCoder {
 public:
  SoftmaxCrossEntropySyntheticLossCoder(const std::vector<Tensor *> &in_tensors,
                                        const std::vector<Tensor *> &out_tensors, const LiteGraph::Node *node,
                                        size_t node_index, Target target)
      : SyntheticLossBaseCoder(in_tensors, out_tensors, node, node_index, target) {}
  ~SoftmaxCrossEntropySyntheticLossCoder() override = default;

  int CollectTrainingInfo(TrainingMemoryPlan *plan) override;
  int DoTrainingCode(CoderContext *const context) override;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SYNTHETIC_SOFTMAX_CROSS_ENTROPY_SYNTHETIC_LOSS_CODER_H_
