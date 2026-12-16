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
#ifndef LITE_LLM_SRC_BACKEND_COMMON_BUILTIN_EXECUTORS_H
#define LITE_LLM_SRC_BACKEND_COMMON_BUILTIN_EXECUTORS_H

namespace mslite_llm {

/// Registers the executors of every backend compiled into the engine. Exactly
/// one definition is linked, selected by CMake per backend switch: the real
/// registration TU of each enabled backend directory, or the no-op stub in
/// builtin_executors_stub.cc when no backend is on. Called once from
/// RegisterBuiltinGraphNodes, so the executor objects are linked in whenever
/// the graph nodes are (matters for the static engine archive).
void RegisterBuiltinExecutors();

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_BACKEND_COMMON_BUILTIN_EXECUTORS_H
