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
#ifndef MSLITE_LLM_EXAMPLES_MSLITE_COMMON_H_
#define MSLITE_LLM_EXAMPLES_MSLITE_COMMON_H_

#include "llm/llm_types.h"

namespace mslite_llm::examples {
const char *StatusName(MSLLMStatus status);
bool PrintModelInfo(const char *path);
}  // namespace mslite_llm::examples

#endif  // MSLITE_LLM_EXAMPLES_MSLITE_COMMON_H_
