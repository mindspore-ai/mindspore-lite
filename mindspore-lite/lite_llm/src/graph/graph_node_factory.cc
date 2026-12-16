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
#include "graph/graph_node_factory.h"

#include <map>
#include <mutex>

#include "backend/common/builtin_executors.h"
#include "graph/graph_node_base.h"
#include "graph/llm_graph_node.h"
#include "graph/vision_graph_node.h"
#include "speculative/dflash/dflash_predict_graph_node.h"
#include "speculative/dflash/dflash_target_graph_node.h"

namespace mslite_llm {

GraphNodeFactory &GraphNodeFactory::Instance() {
  static GraphNodeFactory instance;
  return instance;
}

bool GraphNodeFactory::Register(const std::string &kind, GraphNodeCreator creator) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (kind.empty() || !creator || creators_.count(kind) != 0) {
    return false;
  }
  creators_.emplace(kind, std::move(creator));
  return true;
}

std::unique_ptr<GraphNodeBase> GraphNodeFactory::Create(const std::string &kind) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = creators_.find(kind);
  return it == creators_.end() ? nullptr : it->second();
}

void RegisterBuiltinGraphNodes() {
  auto &nodes = GraphNodeFactory::Instance();
  nodes.Register("llm", [] { return std::make_unique<LlmGraphNode>(); });
  nodes.Register("vision", [] { return std::make_unique<VisionGraphNode>(); });
  nodes.Register("dflash_target", [] { return std::make_unique<DFlashTargetGraphNode>(); });
  nodes.Register("dflash_predict", [] { return std::make_unique<DFlashPredictGraphNode>(); });
  // Executor registration of the compiled-in backends (CMake-selected TU); a
  // call from here, not a static initializer, keeps them linked whenever the
  // nodes are.
  RegisterBuiltinExecutors();
}

}  // namespace mslite_llm
