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
// InnerSwiGLUProj kernel entry (hand-written Cube + SwiGLU epilogue).
#include "./inner_swi_glu_proj_kernel.h"

using namespace AscendC;  // NOLINT(build/namespaces)

// The kernel entry and tiling macros must remain in the global namespace: CANN's
// generated wrapper invokes the entry by its bare (macro-renamed) name from global
// scope, so a namespaced entry is invisible to it ("use of undeclared identifier").
extern "C" __global__ __aicore__ void inner_swi_glu_proj(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace,
                                                         GM_ADDR tiling) {
  REGISTER_TILING_DEFAULT(inner_swiglu_proj_tiling::InnerSwiGLUProjTilingData);
  GET_TILING_DATA(tilingData, tiling);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
  TPipe pipe;
  InnerSwiGLUProj::InnerSwiGLUProjKernel op;
  op.Init(x1, x2, y, &tilingData, &pipe);
  op.Process();
}
