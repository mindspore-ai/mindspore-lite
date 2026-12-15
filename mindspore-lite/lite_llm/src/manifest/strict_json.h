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
//! Strict JSON reader for metadata embedded in a package (lora_meta.json).
//! Unlike the lenient manifest-facing JsonParser, it rejects every JSON
//! construct the LoRA layout contract does not use, so a malformed or hostile
//! package can never be read as a valid layout.
#ifndef LITE_LLM_SRC_MANIFEST_STRICT_JSON_H
#define LITE_LLM_SRC_MANIFEST_STRICT_JSON_H

#include <string>

#include "manifest/json_parser.h"

namespace mslite_llm {
namespace json {

/// Parse one complete JSON document into `value` under the strict contract:
/// unsigned integers only (digits kept verbatim in `number_token`, so 64-bit
/// fields lose no precision), no duplicate keys, nesting <= 32, tokens <= 1 MiB,
/// no UTF-8 BOM and no NUL bytes. Returns false on the first violation and,
/// when `error` is non-null, stores the reason.
bool ParseStrictJson(const std::string &content, JsonValue *value, std::string *error);

}  // namespace json
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_MANIFEST_STRICT_JSON_H
