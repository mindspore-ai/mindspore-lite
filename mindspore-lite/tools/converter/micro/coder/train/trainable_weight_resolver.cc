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

#include "tools/converter/micro/coder/train/trainable_weight_resolver.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
int TrainableWeightResolver::Resolve(const ForwardNode &forward_node,
                                     const std::vector<size_t> &trainable_input_indices,
                                     TrainingGraph *training_graph) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  for (auto input_index : trainable_input_indices) {
    if (input_index >= forward_node.inputs.size()) {
      continue;
    }
    auto tensor_id = forward_node.inputs.at(input_index);
    if (!(tensor_id < training_graph->forward_tensors.size())) {
      MS_LOG(ERROR) << "trainable tensor id is out of range: " << tensor_id;
      return RET_ERROR;
    }
    auto &tensor = training_graph->forward_tensors.at(tensor_id);
    if (!tensor.is_const) {
      MS_LOG(ERROR) << "trainable parameter must be constant: node=" << forward_node.name << ", tensor=" << tensor.name;
      return RET_NOT_SUPPORT;
    }
    tensor.is_active_train_weight = true;
    training_graph->retain_forward_tensors.emplace(tensor_id);
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
