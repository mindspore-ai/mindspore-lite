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
#include <memory>
#include <string>

#include "backend/common/builtin_executors.h"
#include "backend/common/graph_executor.h"
#include "backend/nnrt/nnrt_graph_executor.h"

namespace mslite_llm {

// Compiled only when MSLITE_LLM_ENABLE_NNRT is on (backend/CMakeLists.txt adds
// this directory and drops the stub TU), so the "nnrt" registration exists
// exactly when NnrtGraphExecutor is linked.
void RegisterBuiltinExecutors() {
  GraphExecutorFactory::Instance().Register("nnrt", [] { return std::make_unique<NnrtGraphExecutor>(); });
}

}  // namespace mslite_llm
