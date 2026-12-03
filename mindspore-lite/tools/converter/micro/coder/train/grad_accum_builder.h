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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_GRAD_ACCUM_BUILDER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_GRAD_ACCUM_BUILDER_H_

#include "tools/converter/micro/coder/train/training_graph.h"

namespace mindspore::lite::micro {
class GradAccumBuilder {
 public:
  int AddContribution(TrainTensorId forward_tensor_id, GradTensorId contribution_grad_id,
                      TrainingGraph *training_graph) const;
  int ResolveGradient(TrainTensorId forward_tensor_id, TrainingGraph *training_graph,
                      GradTensorId *resolved_grad_id) const;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_GRAD_ACCUM_BUILDER_H_
