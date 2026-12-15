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
#ifndef LITE_LLM_SRC_GRAPH_GRAPH_NODE_LOG_H
#define LITE_LLM_SRC_GRAPH_GRAPH_NODE_LOG_H

#include <iostream>

// Diagnostics of the graph layer, on the same stream as the backend logs.
// A function, not a macro: type-safe and debuggable.
inline std::ostream &GraphLogError() { return ::std::cerr << "[ERROR] graph: "; }

#endif  // LITE_LLM_SRC_GRAPH_GRAPH_NODE_LOG_H
