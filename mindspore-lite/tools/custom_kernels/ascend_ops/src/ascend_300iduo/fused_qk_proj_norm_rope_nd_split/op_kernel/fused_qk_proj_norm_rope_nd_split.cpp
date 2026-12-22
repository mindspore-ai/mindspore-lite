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

#include "fused_qk_proj_norm_rope_nd_split.h"  // NOLINT(build/include_subdir)

namespace {
// #lizard forgives
extern "C" __global__ __aicore__ void fused_qk_proj_norm_rope_nd_split(GM_ADDR x1, GM_ADDR wq, GM_ADDR wk,
                                                                       GM_ADDR gamma_q, GM_ADDR gamma_k, GM_ADDR cos,
                                                                       GM_ADDR sin, GM_ADDR q_img, GM_ADDR q_txt,
                                                                       GM_ADDR k, GM_ADDR k_txt, GM_ADDR workspaceGM,
                                                                       GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(tiling_detail::FusedQkProjNormRopeNdSplitTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
  (void)workspaceGM;
  TPipe pipe;
  FusedQkProjNormRopeNdSplit::FusedQkProjNormRopeNdSplit op;
  op.Init(x1, wq, wk, gamma_q, gamma_k, cos, sin, q_img, q_txt, k, k_txt, &tilingData, &pipe);
  op.Process();
}
}  // namespace
