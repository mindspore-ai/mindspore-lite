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

#ifndef FUSED_MODULATED_RESIDUAL_LAYER_NORM_TILING_DATA_H
#define FUSED_MODULATED_RESIDUAL_LAYER_NORM_TILING_DATA_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// FusedModulatedResidualLayerNormTilingData MUST stay in the global namespace:
// CANN's REGISTER_TILING_DEFAULT / GET_TILING_DATA autogen reference this
// struct from global scope. Mirrored byte-for-byte by
// op_host/fused_modulated_residual_layer_norm_tiling.h (both sides carry a
// static_assert on the size so a one-sided edit fails loudly instead of
// silently shifting the GET_TILING_DATA layout).
//
// Field meanings:
//   coreNum   actual launch blockDim (cores that got at least one row block)
//   rows      flattened row count M (NZ: prefix * m1t * 16, pad rows included)
//   hidden    row length N (== gate/scale row length; multiple of 16)
//   rowBlock  rows per striped block R (the kernel re-clamps it)
//   splitRow  first splitRow rows select gate/scale row 1 (text), the rest
//             row 0 (image); 0 <= splitRow <= rows
//   isNz      1 = x1/x2/r/y are FRACTAL_NZ storage, 0 = ND
//   m1t       NZ row-fractal count (storage dim d-3); 0 for ND
//   epsilon   LayerNorm epsilon (added to the biased variance)
//   x2Scale   scale folded into tanh(gate) (undoes the AllReduce 1/16
//             pre-scale at the deployment site); 1.0 when unused
//   invHidden 1.0f / hidden
constexpr int kFusedModulatedResidualLayerNormTilingAlign = 8;
#pragma pack(push, 8)
struct alignas(kFusedModulatedResidualLayerNormTilingAlign) FusedModulatedResidualLayerNormTilingData {
  uint32_t coreNum;
  uint32_t rows;
  uint32_t hidden;
  uint32_t rowBlock;
  uint32_t splitRow;
  uint32_t isNz;
  uint32_t m1t;
  uint32_t reserved0;
  float epsilon;
  float x2Scale;
  float invHidden;
  float reserved1;
};
#pragma pack(pop)
static_assert(sizeof(FusedModulatedResidualLayerNormTilingData) == 48, "tiling struct size");

#endif  // FUSED_MODULATED_RESIDUAL_LAYER_NORM_TILING_DATA_H
