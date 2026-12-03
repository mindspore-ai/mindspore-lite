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

#include "tools/converter/micro/coder/train/qas_train_node_coder_registry.h"

#include <mutex>
#include <utility>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/train/training_backend_registry.h"

namespace mindspore::lite::micro {
namespace {
constexpr int kNonBackwardRegistryKey = 0;
}  // namespace

int QasTrainNodeCoderRegistry::Register(TrainNodeKind kind, int primitive_type, Creator creator,
                                        const std::string &builtin_custom_type) {
  MS_CHECK_TRUE_MSG(creator != nullptr, RET_NULL_PTR, "QAS TrainNodeCoder creator is nullptr.");
  // Non-backward nodes carry no primitive/custom information and collapse to the original
  // constant key, preserving the behavior from before this dimension existed.
  const bool is_backward = kind == TrainNodeKind::kBackward;
  const auto key = std::make_tuple(kind, is_backward ? primitive_type : kNonBackwardRegistryKey,
                                   is_backward ? builtin_custom_type : std::string{});
  if (!(creators_.emplace(key, std::move(creator)).second)) {
    MS_LOG(ERROR) << "duplicate QAS TrainNodeCoder registration: kind=" << static_cast<int>(kind)
                  << ", primitive_type=" << primitive_type << ", custom_type=" << builtin_custom_type;
    return RET_ERROR;
  }
  return RET_OK;
}

std::tuple<TrainNodeKind, int, std::string> QasTrainNodeCoderRegistry::RegistryKey(const TrainNode &node) {
  if (node.kind != TrainNodeKind::kBackward) {
    return std::make_tuple(node.kind, kNonBackwardRegistryKey, std::string{});
  }
  // Built-in custom operators (e.g. Conv3D) always carry node_type_ ==
  // schema::PrimitiveType_Custom; the type name must be part of the key so distinct custom
  // operators do not displace each other.
  const std::string custom_type =
    node.forward_node == nullptr ? std::string{} : BuiltinCustomTypeOf(*node.forward_node);
  return std::make_tuple(node.kind, node.primitive_type, custom_type);
}

std::unique_ptr<TrainNodeCoder> QasTrainNodeCoderRegistry::Create(const TrainNode &node) const {
  auto iter = creators_.find(RegistryKey(node));
  return iter == creators_.end() ? nullptr : iter->second();
}

std::unique_ptr<TrainNodeCoder> CreateQasTrainNodeCoder(const TrainNode &node) {
  static QasTrainNodeCoderRegistry registry;
  static int register_ret = RET_ERROR;
  static std::once_flag register_once;
  std::call_once(register_once, []() { register_ret = RegisterDefaultQasTrainNodeCoders(&registry); });
  if (register_ret != RET_OK) {
    MS_LOG(ERROR) << "register default QAS TrainNodeCoders failed.";
    return nullptr;
  }
  return registry.Create(node);
}
}  // namespace mindspore::lite::micro
