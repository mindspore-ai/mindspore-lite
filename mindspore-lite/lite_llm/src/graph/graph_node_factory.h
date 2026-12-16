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
#ifndef LITE_LLM_SRC_GRAPH_GRAPH_NODE_FACTORY_H
#define LITE_LLM_SRC_GRAPH_GRAPH_NODE_FACTORY_H

#include <functional>
#include <map>
#include <mutex>
#include <memory>
#include <string>

#include "../llm_types_internal.h"
#include "graph/graph_node_base.h"

namespace mslite_llm {

using GraphNodeCreator = std::function<std::unique_ptr<GraphNodeBase>()>;

/// Registry of node implementations, key = graphs.<id>.kind.
class GraphNodeFactory {
 public:
  static GraphNodeFactory &Instance();
  // Returns false when \p kind is already registered.
  bool Register(const std::string &kind, GraphNodeCreator creator);
  // nullptr when \p kind has no node implementation.
  std::unique_ptr<GraphNodeBase> Create(const std::string &kind) const;

 private:
  GraphNodeFactory() = default;
  std::map<std::string, GraphNodeCreator> creators_;
  mutable std::mutex mutex_;
};

/// Register the built-in nodes (``llm``, ``vision``) and executors (``nnrt``).
/// Called by the Pipeline before its first Compile.
void RegisterBuiltinGraphNodes();

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_GRAPH_NODE_FACTORY_H
