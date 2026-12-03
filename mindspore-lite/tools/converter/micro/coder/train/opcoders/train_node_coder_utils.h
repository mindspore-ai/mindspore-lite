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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_TRAIN_NODE_CODER_UTILS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_TRAIN_NODE_CODER_UTILS_H_

#include <string>
#include "tools/converter/micro/coder/train/training_address_resolver.h"
#include "tools/converter/micro/coder/train/training_graph.h"

namespace mindspore::lite::micro {
std::string TrainNodeTag(const TrainNode &node);
std::string FloatLiteral(float value);
const ForwardTensor *ForwardTensorOf(const TrainingGraph &graph, TrainTensorId tensor_id);
int CheckFp32Tensor(const ForwardTensor *tensor, const std::string &owner);
GradTensorId OutputGradForTensor(const TrainNode &node, TrainTensorId tensor_id);
std::string OptionalGradAddr(const TrainingAddressResolver &addresses, GradTensorId grad_id);
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_TRAIN_NODE_CODER_UTILS_H_
