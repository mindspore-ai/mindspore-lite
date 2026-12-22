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

#include "fused_modulated_residual_layer_norm_nz.h"  // NOLINT(build/include_subdir)

// Argument order is all Inputs (x1, x2, gate, scale) then all Outputs (r, y)
// then the ABI slots, matching the OpDef declaration order.
namespace {
// #lizard forgives
extern "C" __global__ __aicore__ void fused_modulated_residual_layer_norm_nz(GM_ADDR x1, GM_ADDR x2, GM_ADDR gate,
                                                                             GM_ADDR scale, GM_ADDR r, GM_ADDR y,
                                                                             GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(tiling_detail::FusedModulatedResidualLayerNormNzTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
  (void)workspaceGM;
  TPipe pipe;
  FusedModulatedResidualLayerNormNz::FusedModulatedResidualLayerNormNz op;
  const FusedModulatedResidualLayerNormNz::FusedModulatedResidualLayerNormNz::GmAddrs addrs{x1, x2, gate, scale, r, y};
  op.Init(addrs, &tilingData, &pipe);
  op.Process();
}
}  // namespace
