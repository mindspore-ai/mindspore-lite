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

#include "tools/converter/micro/coder/train/grad_tensor_resolver.h"

#include <string>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
int GradTensorResolver::Create(TrainTensorId forward_tensor_id, GradTensorRole role, TrainNodeId producer,
                               const std::string &suffix, TrainingGraph *training_graph,
                               GradTensorId *grad_tensor_id) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(grad_tensor_id != nullptr, RET_NULL_PTR, "grad tensor id is nullptr.");
  if (!(forward_tensor_id < training_graph->forward_tensors.size())) {
    MS_LOG(ERROR) << "forward tensor id is out of range: " << forward_tensor_id;
    return RET_ERROR;
  }
  const auto &forward_tensor = training_graph->forward_tensors.at(forward_tensor_id);

  GradTensor grad_tensor;
  grad_tensor.id = training_graph->grad_tensors.size();
  grad_tensor.forward_tensor_id = forward_tensor_id;
  grad_tensor.role = role;
  grad_tensor.name = forward_tensor.name + suffix;
  grad_tensor.forward_tensor = forward_tensor.tensor;
  if (forward_tensor.tensor != nullptr) {
    // Both FP32 and QAS training store numerical gradients in FP32. In QAS
    // mode the associated forward tensor may be INT8 or INT32, so its dtype
    // must never determine gradient storage.
    grad_tensor.data_type = kNumberTypeFloat32;
    grad_tensor.shape = forward_tensor.tensor->shape();
  }
  grad_tensor.producers.emplace_back(producer);
  *grad_tensor_id = grad_tensor.id;
  training_graph->grad_tensors.emplace_back(std::move(grad_tensor));
  return RET_OK;
}

int GradTensorResolver::CreateLossSeed(TrainTensorId forward_tensor_id, TrainNodeId producer,
                                       TrainingGraph *training_graph, GradTensorId *grad_tensor_id) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(grad_tensor_id != nullptr, RET_NULL_PTR, "grad tensor id is nullptr.");
  return Create(forward_tensor_id, GradTensorRole::kLossSeed, producer, "_loss_grad", training_graph, grad_tensor_id);
}

int GradTensorResolver::CreateContribution(TrainTensorId forward_tensor_id, GradTensorRole role, TrainNodeId producer,
                                           TrainingGraph *training_graph, GradTensorId *grad_tensor_id) const {
  MS_CHECK_TRUE_MSG(training_graph != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(grad_tensor_id != nullptr, RET_NULL_PTR, "grad tensor id is nullptr.");
  return Create(forward_tensor_id, role, producer, "_grad", training_graph, grad_tensor_id);
}
}  // namespace mindspore::lite::micro
