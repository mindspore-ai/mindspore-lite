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

#include "fused_modulated_residual_layer_norm.h"  // NOLINT(build/include_subdir)

// The kernel entry and tiling macros must remain in the global namespace.
// Argument order is all Inputs (x1, x2, gate, scale) then all Outputs (r, y)
// then the ABI slots, matching the OpDef declaration order.
extern "C" __global__ __aicore__ void fused_modulated_residual_layer_norm(GM_ADDR x1, GM_ADDR x2, GM_ADDR gate,
                                                                          GM_ADDR scale, GM_ADDR r, GM_ADDR y,
                                                                          GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(FusedModulatedResidualLayerNormTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  // Atlas 300I Duo (dav_m200) runs pure-vector kernels as unified AICore
  // tasks; AIV-only task metadata is not a supported inference launch mode.
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
  (void)workspaceGM;  // no device workspace; ABI keeps the slot
  TPipe pipe;
  // ONE kernel instance for both storage paths: the tiling detects NZ vs ND
  // from the storage shape of x1 and the class branches at run time. Keeping a
  // single instantiation is deliberate -- the previous two-template version
  // compiled a second copy of the arithmetic whose modulation Mul consumed the
  // [N] table with a 16-lane row cursor that never reset (NZ instance only).
  FusedModulatedResidualLayerNorm::FusedModulatedResidualLayerNormKernel op;
  const FusedModulatedResidualLayerNorm::FusedModulatedResidualLayerNormKernel::GmAddrs addrs{x1,    x2, gate,
                                                                                              scale, r,  y};
  op.Init(addrs, &tilingData, &pipe);
  op.Process();
}
