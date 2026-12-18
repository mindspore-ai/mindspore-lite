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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_LSTM_GRAD_MICRO_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_LSTM_GRAD_MICRO_FP32_H

#include <stddef.h>
#include "nnacl_c/op_base.h"
#include "nnacl_c/fp32_grad/lstm_grad_fp32.h"

#ifdef __cplusplus
extern "C" {
#endif

// Deterministic float count of the workspace block required by LstmBackwardFp32
// for the given (unidirectional, single-layer) LSTM shape. Layout in floats:
//   [0,              6*T*B*H)  saved per-step activations h,c,i,o,f,g
//   [..,     .. + T*B*I)       dX sink, used only when dx == NULL
//   [..,     .. + 2*B*H)       running dH and dC
//   [..,     recompute gemm)   gemm workspace of the forward recompute pass
//   [..,     .. + B*4*H)       gate pre-activation temp of the recompute pass
//   [..,     .. + GetRunWorkspaceSize) input-step scratch (also hosts dA)
int LstmBackwardWorkspaceFloats(int seq_len, int batch, int input_size, int hidden_size);

// Single-layer unidirectional LSTM backward (BPTT) for Micro generated C.
// Recomputes the forward recurrence from the retained inputs and then runs the
// backward recurrence, accumulating each present parameter gradient over all
// steps; the caller must zero every non-NULL dw_i/dw_h/db before the call.
// Weight layout is raw ONNX/IOFG row-major: w_i [4H,I], w_h [4H,H],
// bias [8H] = [input bias 4H, state bias 4H]; both bias halves receive the
// same summed dA gradient. x is [T,B,I]; dy is [T,B,H]; init_h/init_c hold B*H
// floats; optional dh/dc are B*H final-state gradient seeds (NULL -> zeros).
// Optional pointers: bias, dy, dh, dc, dx, dw_i, dw_h and db may be NULL; each
// is only read or written after its own NULL check. A NULL dy/dh/dc contributes a zero
// gradient seed. When dx is NULL the per-step input gradient is written to an
// internal discard sink. No aliasing between any of the output pointers is
// assumed or required. Stateless and heap-free.
// workspace_floats is the capacity of workspace in float elements; it must be
// at least LstmBackwardWorkspaceFloats(seq_len, batch, input_size, hidden) and
// is validated before any workspace byte is touched, so an undersized buffer
// fails with an error instead of corrupting memory.
int LstmBackwardFp32(const float *x, const float *w_i, const float *w_h, const float *bias, const float *init_h,
                     const float *init_c, const float *dy, const float *dh, const float *dc, float *dx, float *dw_i,
                     float *dw_h, float *db, float *workspace, size_t workspace_floats,
                     const LstmGradParameter *lstm_param);

#ifdef __cplusplus
}
#endif
#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_LSTM_GRAD_MICRO_FP32_H
