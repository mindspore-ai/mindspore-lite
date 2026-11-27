/** * copy from https://gitcode.com/cann/ops-transformer/tree/master/attention/chunk_gated_delta_rule
 *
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

/*!
 * \file inner_chunk_gated_delta_rule_tiling_key.h
 * \brief inner_chunk_gated_delta_rule tiling key definitions
 */

#ifndef INNER_CHUNK_GATED_DELTA_RULE_TILING_KEY_H
#define INNER_CHUNK_GATED_DELTA_RULE_TILING_KEY_H

#include <cstdint>

// Tiling-key buckets for the kernel dispatch (values are part of the op's
// tiling-key contract with the CANN autogen; keep in sync with the kernel entry).
namespace InnerChunkGatedDeltaRule {
constexpr uint64_t TILING_KEY_CGDR_BF16_STATE = 0UL;
constexpr uint64_t TILING_KEY_CGDR_FP32_STATE = 1UL;
}  // namespace InnerChunkGatedDeltaRule

#endif  // INNER_CHUNK_GATED_DELTA_RULE_TILING_KEY_H
