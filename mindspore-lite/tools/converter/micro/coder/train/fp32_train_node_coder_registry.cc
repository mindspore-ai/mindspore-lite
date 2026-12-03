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

#include "tools/converter/micro/coder/train/fp32_train_node_coder_registry.h"
#include <mutex>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
constexpr int kNonBackwardRegistryKey = 0;
}  // namespace

int Fp32TrainNodeCoderRegistry::Register(TrainNodeKind kind, int primitive_type, Creator creator) {
  MS_CHECK_TRUE_MSG(creator != nullptr, RET_NULL_PTR, "TrainNodeCoder creator is nullptr.");
  const auto key = std::make_pair(kind, kind == TrainNodeKind::kBackward ? primitive_type : kNonBackwardRegistryKey);
  if (!(creators_.emplace(key, std::move(creator)).second)) {
    MS_LOG(ERROR) << "duplicate FP32 TrainNodeCoder registration: kind=" << static_cast<int>(kind)
                  << ", primitive_type=" << primitive_type;
    return RET_ERROR;
  }
  return RET_OK;
}

int Fp32TrainNodeCoderRegistry::RegistryPrimitiveType(const TrainNode &node) {
  return node.kind == TrainNodeKind::kBackward ? node.primitive_type : kNonBackwardRegistryKey;
}

std::unique_ptr<TrainNodeCoder> Fp32TrainNodeCoderRegistry::Create(const TrainNode &node) const {
  auto iter = creators_.find(std::make_pair(node.kind, RegistryPrimitiveType(node)));
  return iter == creators_.end() ? nullptr : iter->second();
}

std::unique_ptr<TrainNodeCoder> CreateFp32TrainNodeCoder(const TrainNode &node) {
  static Fp32TrainNodeCoderRegistry registry;
  static int register_ret = RET_ERROR;
  static std::once_flag register_once;
  std::call_once(register_once, []() { register_ret = RegisterDefaultFp32TrainNodeCoders(&registry); });
  if (register_ret != RET_OK) {
    MS_LOG(ERROR) << "register default FP32 TrainNodeCoders failed.";
    return nullptr;
  }
  return registry.Create(node);
}
}  // namespace mindspore::lite::micro
