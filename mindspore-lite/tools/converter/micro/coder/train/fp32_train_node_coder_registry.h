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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_FP32_TRAIN_NODE_CODER_REGISTRY_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_FP32_TRAIN_NODE_CODER_REGISTRY_H_

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
class Fp32TrainNodeCoderRegistry {
 public:
  using Creator = std::function<std::unique_ptr<TrainNodeCoder>()>;

  // builtin_custom_type is non-empty only for built-in custom operators (node_type_ ==
  // schema::PrimitiveType_Custom, e.g. "Conv3D"); the default "" keeps existing registration
  // and lookup behavior unchanged. The dimension matches Fp32GradRuleRegistry and the forward
  // OpCoderFactory's CoderKey::builtin_custom_type_.
  int Register(TrainNodeKind kind, int primitive_type, Creator creator, const std::string &builtin_custom_type = "");
  std::unique_ptr<TrainNodeCoder> Create(const TrainNode &node) const;

 private:
  // Composite registry key: (kind, primitive_type, builtin_custom_type). Non-backward nodes
  // carry no primitive/custom information and collapse to the original constant key.
  static std::tuple<TrainNodeKind, int, std::string> RegistryKey(const TrainNode &node);

  std::map<std::tuple<TrainNodeKind, int, std::string>, Creator> creators_;
};

int RegisterDefaultFp32TrainNodeCoders(Fp32TrainNodeCoderRegistry *registry);
std::unique_ptr<TrainNodeCoder> CreateFp32TrainNodeCoder(const TrainNode &node);
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_FP32_TRAIN_NODE_CODER_REGISTRY_H_
