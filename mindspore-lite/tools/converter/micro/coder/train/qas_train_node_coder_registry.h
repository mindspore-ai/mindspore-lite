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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_QAS_TRAIN_NODE_CODER_REGISTRY_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_QAS_TRAIN_NODE_CODER_REGISTRY_H_

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
class QasTrainNodeCoderRegistry {
 public:
  using Creator = std::function<std::unique_ptr<TrainNodeCoder>()>;

  // builtin_custom_type disambiguates custom backward operators (PrimitiveType_Custom);
  // non-backward and schema-operator registrations leave it empty. Mirrors the FP32 side.
  int Register(TrainNodeKind kind, int primitive_type, Creator creator, const std::string &builtin_custom_type = "");
  std::unique_ptr<TrainNodeCoder> Create(const TrainNode &node) const;

 private:
  static std::tuple<TrainNodeKind, int, std::string> RegistryKey(const TrainNode &node);
  std::map<std::tuple<TrainNodeKind, int, std::string>, Creator> creators_;
};

int RegisterDefaultQasTrainNodeCoders(QasTrainNodeCoderRegistry *registry);
std::unique_ptr<TrainNodeCoder> CreateQasTrainNodeCoder(const TrainNode &node);
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_QAS_TRAIN_NODE_CODER_REGISTRY_H_
