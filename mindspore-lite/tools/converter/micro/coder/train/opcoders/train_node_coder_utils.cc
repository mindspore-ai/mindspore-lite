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

#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"
#include <limits>
#include <sstream>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
std::string TrainNodeTag(const TrainNode &node) {
  return "    /* train_node_id=" + std::to_string(node.id) + " kind=" + std::to_string(static_cast<int>(node.kind)) +
         " name=" + node.name + " */\n";
}

std::string FloatLiteral(float value) {
  std::ostringstream oss;
  oss.precision(std::numeric_limits<float>::max_digits10);
  oss << value;
  auto result = oss.str();
  if (result.find('.') == std::string::npos && result.find('e') == std::string::npos &&
      result.find('E') == std::string::npos) {
    result += ".0";
  }
  return result + "f";
}

const ForwardTensor *ForwardTensorOf(const TrainingGraph &graph, TrainTensorId tensor_id) {
  return tensor_id < graph.forward_tensors.size() ? &graph.forward_tensors.at(tensor_id) : nullptr;
}

int CheckFp32Tensor(const ForwardTensor *tensor, const std::string &owner) {
  if (!(tensor != nullptr && tensor->tensor != nullptr)) {
    MS_LOG(ERROR) << owner << " forward tensor is nullptr.";
    return RET_NULL_PTR;
  }
  if (!(tensor->tensor->data_type() == kNumberTypeFloat32)) {
    MS_LOG(ERROR) << owner << " only supports FP32 tensor: " << tensor->name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensor->tensor->ElementsNum() > 0)) {
    MS_LOG(ERROR) << owner << " requires a static non-empty tensor: " << tensor->name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

GradTensorId OutputGradForTensor(const TrainNode &node, TrainTensorId tensor_id) {
  for (size_t i = 0; i < node.output_tensor_ids.size() && i < node.output_grad_ids.size(); ++i) {
    if (node.output_tensor_ids.at(i) == tensor_id) {
      return node.output_grad_ids.at(i);
    }
  }
  return kInvalidGradTensorId;
}

std::string OptionalGradAddr(const TrainingAddressResolver &addresses, GradTensorId grad_id) {
  return grad_id == kInvalidGradTensorId ? "NULL" : addresses.GradAddr(grad_id);
}
}  // namespace mindspore::lite::micro
