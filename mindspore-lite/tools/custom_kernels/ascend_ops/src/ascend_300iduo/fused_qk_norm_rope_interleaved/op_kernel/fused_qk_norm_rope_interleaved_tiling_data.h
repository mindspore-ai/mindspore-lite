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

#ifndef FUSED_QK_NORM_ROPE_INTERLEAVED_TILING_DATA_H
#define FUSED_QK_NORM_ROPE_INTERLEAVED_TILING_DATA_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// MUST stay byte-identical to op_host/fused_qk_norm_rope_interleaved_tiling.h.
// The namespace-qualified name is what REGISTER_TILING_DEFAULT receives.
namespace tiling_detail {
constexpr int kFusedQKNormRopeInterleavedTilingAlign = 8;
#pragma pack(push, 8)
struct alignas(kFusedQKNormRopeInterleavedTilingAlign) FusedQKNormRopeInterleavedTilingData {
  uint32_t coreNum;
  uint32_t b;
  uint32_t s;
  uint32_t h;
  uint32_t nh;
  uint32_t d;
  float epsilon;
  float invD;
  uint32_t dtypeFlag;
  uint32_t rowBlock;
};
#pragma pack(pop)
static_assert(sizeof(FusedQKNormRopeInterleavedTilingData) == 40, "tiling struct size");
}  // namespace tiling_detail

#endif  // FUSED_QK_NORM_ROPE_INTERLEAVED_TILING_DATA_H
