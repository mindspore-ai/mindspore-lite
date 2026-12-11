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

/* fused_causal_conv_silu.cpp FusedCausalConvSilu device entry (A2, AIV vector only).
 *
 * The interface dtype (IO) is FP16 or BF16 — the kev-4b graph is fp16 end-to-end and passes
 * fp16 straight through, while older exports fed bf16 through two boundary casts. Both share
 * one fp32 compute body (fused_causal_conv_silu_body.h); the entry dispatches on tiling.isFp16
 * exactly like ChunkGatedDeltaRule. conv_state_in ([B, K, C]) supplies the first window's
 * left context (rows 1..k-1); fresh sequences pass a zeros constant, whose rows reproduce the
 * zero pad, so one entry serves both fresh and continuation windows.
 */

#include "kernel_operator.h"
#include "fused_causal_conv_silu_body.h"

using namespace AscendC;  // NOLINT(build/namespaces): AscendC kernels are written inside the AscendC namespace

extern "C" __global__ __aicore__ void fused_causal_conv_silu(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR seq_len,
                                                             GM_ADDR conv_state_in, GM_ADDR y, GM_ADDR conv_state,
                                                             GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(fused_causal_conv_silu_tiling_detail::FusedCausalConvSiluTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    if (tiling.isFp16 != 0) {
      RunKernel<half>(x, weight, bias, seq_len, conv_state_in, y, conv_state, tiling);
    } else {
      RunKernel<bfloat16_t>(x, weight, bias, seq_len, conv_state_in, y, conv_state, tiling);
    }
  }
}
