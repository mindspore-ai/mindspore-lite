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

#include "tools/converter/micro/coder/train/training_address_resolver.h"
#include "tools/converter/micro/coder/generator/component/component.h"

namespace mindspore::lite::micro {
std::string TrainingAddressResolver::BufferAddr(size_t offset) const {
  if (kBufferPrefixName == nullptr) {
    return "";
  }
  return "((float *)((uint8_t *)(" + std::string(kBufferPrefixName) + ") + " + std::to_string(offset) + "))";
}

std::string TrainingAddressResolver::ForwardAddr(TrainTensorId tensor_id) const {
  if (allocator_ == nullptr || tensor_id >= graph_.forward_tensors.size()) {
    return "";
  }
  auto *tensor = graph_.forward_tensors.at(tensor_id).tensor;
  if (tensor == nullptr) {
    return "";
  }
  const auto dtype = tensor->data_type();
  if (dtype != kNumberTypeFloat32 && dtype != kNumberTypeFloat && dtype != kNumberTypeInt8 &&
      dtype != kNumberTypeUInt8 && dtype != kNumberTypeInt32) {
    return "";
  }
  // Training gradients use FP32 storage, while retained QAS forward values
  // keep their quantized dtype. The generated caller casts the returned
  // symbol according to the kernel signature.
  return allocator_->GetRuntimeAddr(tensor);
}

std::string TrainingAddressResolver::GradAddr(GradTensorId grad_id) const {
  const auto *object = memory_plan_.GetGradObject(grad_id);
  if (object == nullptr || object->offset == kInvalidTrainingMemoryOffset) {
    return "";
  }
  return BufferAddr(object->offset);
}

std::string TrainingAddressResolver::ScratchAddr(TrainNodeId node_id) const {
  const auto *object = memory_plan_.GetScratchObject(node_id);
  if (object == nullptr || object->offset == kInvalidTrainingMemoryOffset) {
    return "";
  }
  return BufferAddr(object->offset);
}

std::string TrainingAddressResolver::OptimizerStateAddr(TrainTensorId tensor_id, OptimizerStateRole role) const {
  const auto *object = memory_plan_.GetOptimizerStateObject(tensor_id, role);
  if (object == nullptr || object->offset == kInvalidTrainingMemoryOffset) {
    return "";
  }
  return BufferAddr(object->offset);
}
}  // namespace mindspore::lite::micro
