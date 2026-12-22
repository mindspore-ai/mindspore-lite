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

#ifndef OP_TILING_OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_TILING_H
#define OP_TILING_OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_TILING_H

#include <stdint.h>

// The tiling struct stays byte-identical to the kernel-side mirror in
// op_kernel/fused_modulated_residual_layer_norm_nz_tiling_data.h.
namespace tiling_detail {
#pragma pack(push, 8)
struct FusedModulatedResidualLayerNormNzTilingData {
  uint32_t coreNum = 0;   // block dim actually launched
  uint32_t rows = 0;      // flattened row count M (multiple of 16)
  uint32_t hidden = 0;    // row length N (multiple of 16)
  uint32_t splitRow = 0;  // rows [0, splitRow) use gate/scale row 1 (text)
  uint32_t m1 = 0;        // rows / 16 (NZ row fractals of y)
  uint32_t n1 = 0;        // hidden / 16 (NZ column fractals of y)
  uint32_t reserved0 = 0;
  uint32_t reserved1 = 0;
  float epsilon = 1e-5f;   // LayerNorm epsilon
  float x2Scale = 1.0f;    // pre-scale folded into tanh(gate)
  float invHidden = 0.0f;  // 1.0f / hidden
  float reserved2 = 0.0f;
};
#pragma pack(pop)
}  // namespace tiling_detail
static_assert(sizeof(tiling_detail::FusedModulatedResidualLayerNormNzTilingData) == 48, "tiling struct size");

#endif  // OP_TILING_OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_TILING_H
