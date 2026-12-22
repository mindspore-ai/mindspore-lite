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

#ifndef OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_TILING_DATA_H
#define OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_TILING_DATA_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// Kernel-side mirror (byte-identical) of
// op_host/fused_modulated_residual_layer_norm_nz_tiling.h.
namespace tiling_detail {
#pragma pack(push, 8)
struct FusedModulatedResidualLayerNormNzTilingData {
  uint32_t coreNum;
  uint32_t rows;
  uint32_t hidden;
  uint32_t splitRow;
  uint32_t m1;
  uint32_t n1;
  uint32_t reserved0;
  uint32_t reserved1;
  float epsilon;
  float x2Scale;
  float invHidden;
  float reserved2;
};
#pragma pack(pop)
}  // namespace tiling_detail
static_assert(sizeof(tiling_detail::FusedModulatedResidualLayerNormNzTilingData) == 48, "tiling struct size");

#endif  // OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_TILING_DATA_H
