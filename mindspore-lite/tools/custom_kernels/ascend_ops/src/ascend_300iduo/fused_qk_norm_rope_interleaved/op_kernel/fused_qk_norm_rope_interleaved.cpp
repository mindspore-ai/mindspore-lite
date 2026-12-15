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

#include "fused_qk_norm_rope_interleaved.h"  // NOLINT(build/include_subdir)

namespace {
struct FusedQKNormRopeArgs {
  GM_ADDR x;
  GM_ADDR gamma;
  GM_ADDR cos;
  GM_ADDR sin;
  GM_ADDR y;
  const tiling_detail::FusedQKNormRopeInterleavedTilingData *tiling;
};

template <typename TIn>
__aicore__ inline void RunFusedQKNormRope(const FusedQKNormRopeArgs &args, TPipe *pipe) {
  FusedQKNormRopeInterleaved::FusedQKNormRopeInterleaved<TIn> op;
  op.Init(args.x, args.gamma, args.cos, args.sin, args.y, args.tiling, pipe);
  op.Process();
}
}  // namespace

// Kernel entry + tiling macros must stay in the global namespace.
extern "C" __global__ __aicore__ void fused_qk_norm_rope_interleaved(GM_ADDR x, GM_ADDR gamma, GM_ADDR cos, GM_ADDR sin,
                                                                     GM_ADDR y, GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(tiling_detail::FusedQKNormRopeInterleavedTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  // Atlas 300I Duo (dav_m200) runs pure-vector kernels as unified AICore tasks.
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
  (void)workspaceGM;  // no device workspace; ABI keeps the slot
  FusedQKNormRopeArgs args{x, gamma, cos, sin, y, &tilingData};
  TPipe pipe;
  if (tilingData.dtypeFlag == 0U) {
    RunFusedQKNormRope<float>(args, &pipe);
  } else {
    RunFusedQKNormRope<half>(args, &pipe);
  }
}
