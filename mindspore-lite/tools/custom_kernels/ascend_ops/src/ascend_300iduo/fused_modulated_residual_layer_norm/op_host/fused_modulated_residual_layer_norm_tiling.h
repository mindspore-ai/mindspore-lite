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

#ifndef OP_TILING_FUSED_MODULATED_RESIDUAL_LAYER_NORM_TILING_H
#define OP_TILING_FUSED_MODULATED_RESIDUAL_LAYER_NORM_TILING_H

#include <stdint.h>

// The tiling struct must live in the global namespace and stay byte-identical
// to op_kernel/fused_modulated_residual_layer_norm_tiling_data.h
// (REGISTER_TILING_DEFAULT maps the GM tiling block onto it verbatim).
#pragma pack(push, 8)
struct FusedModulatedResidualLayerNormTilingData {
  uint32_t coreNum = 0;   // block dim actually launched
  uint32_t rows = 0;      // flattened row count (NZ: prefix*m1t*16, pad rows included)
  uint32_t hidden = 0;    // row length N (multiple of 16)
  uint32_t rowBlock = 0;  // rows per striped block R (1..8)
  uint32_t splitRow = 0;  // rows [0, splitRow) use gate/scale row 1, the rest row 0
  uint32_t isNz = 0;      // 1 = x1/x2/r/y are FRACTAL_NZ storage, 0 = ND
  uint32_t m1t = 0;       // NZ fractal row blocks (storage dim d-3); 0 for ND
  uint32_t reserved0 = 0;
  float epsilon = 1e-5f;   // LayerNorm epsilon
  float x2Scale = 1.0f;    // pre-scale folded into tanh(gate)
  float invHidden = 0.0f;  // 1.0f / hidden
  float reserved1 = 0.0f;
};
#pragma pack(pop)
static_assert(sizeof(FusedModulatedResidualLayerNormTilingData) == 48, "tiling struct size");

#endif  // OP_TILING_FUSED_MODULATED_RESIDUAL_LAYER_NORM_TILING_H
