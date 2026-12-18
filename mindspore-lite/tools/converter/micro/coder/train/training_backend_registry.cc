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

#include "tools/converter/micro/coder/train/training_backend_registry.h"
#include <sstream>

#include "include/errorcode.h"
// schema::Primitive (with value_as_Custom()) comes from the model schema header, which also
// pulls in the PrimitiveType enum and the Custom table of the ops schema.
#include "schema/inner/model_generated.h"
#include "tools/converter/micro/coder/train/fp32_grad_rule_registry.h"
#include "tools/converter/micro/coder/train/fp32_train_node_coder_registry.h"
#include "tools/converter/micro/coder/train/qas_grad_rule_registry.h"
#include "tools/converter/micro/coder/train/qas_train_node_coder_registry.h"

namespace mindspore::lite::micro {
std::string TrainModeName(TrainMode mode) {
  switch (mode) {
    case TrainMode::kFp32:
      return "FP32";
    case TrainMode::kQasInt8:
      return "QAS INT8";
    case TrainMode::kNone:
      return "None";
    default:
      return "Unknown";
  }
}

int RegisterBuiltinGradRulesForMode(TrainMode mode) {
  if (mode == TrainMode::kFp32) {
    return RegisterBuiltinFp32GradRules();
  }
  if (mode == TrainMode::kQasInt8) {
    return RegisterBuiltinQasGradRules();
  }
  return RET_NOT_SUPPORT;
}

std::string BuiltinCustomTypeOf(const ForwardNode &forward_node) {
  // Reuse the already-parsed node_type_: no schema_version dependency, and it matches exactly
  // how forward_node.primitive_type is derived.
  if (forward_node.primitive_type != static_cast<int>(schema::PrimitiveType_Custom)) {
    return "";
  }
  if (forward_node.lite_node == nullptr || forward_node.lite_node->primitive_ == nullptr) {
    return "";
  }
  const auto *primitive = reinterpret_cast<const schema::Primitive *>(forward_node.lite_node->primitive_);
  const auto *custom = primitive->value_as_Custom();
  if (custom == nullptr || custom->type() == nullptr) {
    return "";
  }
  return custom->type()->str();
}

std::string NodeTypeIdentityOf(const ForwardNode &forward_node) {
  std::ostringstream identity;
  identity << "primitive_type=" << forward_node.primitive_type;
  const std::string custom_type = BuiltinCustomTypeOf(forward_node);
  if (!custom_type.empty()) {
    identity << ", custom_type=" << custom_type;
  }
  return identity.str();
}

std::unique_ptr<GradRule> CreateGradRuleForMode(TrainMode mode, const ForwardNode &forward_node) {
  if (mode == TrainMode::kFp32) {
    return Fp32GradRuleRegistry::GetInstance()->Create(forward_node.primitive_type, BuiltinCustomTypeOf(forward_node));
  }
  if (mode == TrainMode::kQasInt8) {
    return QasGradRuleRegistry::GetInstance()->Create(forward_node.primitive_type);
  }
  return nullptr;
}

std::unique_ptr<TrainNodeCoder> CreateTrainNodeCoderForMode(TrainMode mode, const TrainNode &node) {
  if (mode == TrainMode::kFp32) {
    return CreateFp32TrainNodeCoder(node);
  }
  if (mode == TrainMode::kQasInt8) {
    return CreateQasTrainNodeCoder(node);
  }
  return nullptr;
}
}  // namespace mindspore::lite::micro
