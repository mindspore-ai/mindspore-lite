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

/**
 * @file inner_gemma_rms_norm_tiling_data.h
 * @brief Host/device tiling-data contract for InnerGemmaRmsNorm (A2 / arch22).
 *
 * Wrapped in namespace tiling_detail so the type is not declared at global scope; all references
 * (REGISTER_TILING_DEFAULT / GET_TILING_DATA included) use the qualified name, which the CANN
 * tiling macros accept (same pattern as fused_causal_conv_silu / inner_chunk_gated_delta_rule).
 */

#ifndef INNER_GEMMA_RMS_NORM_TILING_DATA_H
#define INNER_GEMMA_RMS_NORM_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace tiling_detail {
constexpr uint32_t kTilingDataAlign = 8;  // tiling-data struct alignment (bytes)
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) InnerGemmaRmsNormTilingData {
  int64_t rows;          // number of normalization rows = numel(x1) / h
  int64_t h;             // last-dim size (1..4096)
  int64_t reps1;         // ceil(h / 64), fp32 whole-reduce repeats for the square-sum
  int64_t pad;           // reps1 * 64 - h, zero-padded tail elements
  float invH;            // 1.0f / h, host-computed (device-side scalar division avoided)
  float epsilon;         // Gemma rms epsilon (attr, default 1e-6)
  uint32_t addResidual;  // add_residual attr: 0 = pure norm, 1 = norm x1 + x2 first
  uint32_t reserved0;    // keeps the struct 8-byte aligned
};
#pragma pack(pop)
}  // namespace tiling_detail

#endif  // INNER_GEMMA_RMS_NORM_TILING_DATA_H
