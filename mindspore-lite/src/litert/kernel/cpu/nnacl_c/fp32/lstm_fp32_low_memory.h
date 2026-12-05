/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_NNACL_FP32_LSTM_FP32_LOW_MEMORY_H_
#define MINDSPORE_NNACL_FP32_LSTM_FP32_LOW_MEMORY_H_

#include "nnacl_c/lstm_parameter.h"

#ifdef __cplusplus
extern "C" {
#endif

void LstmLowMemorySingleBatch(float *output, float *input, const float *weight_i, const float *weight_h,
                              const float *input_bias, const float *state_bias, float *hidden_state, float *cell_state,
                              float *buffer[C9NUM], const LstmParameter *lstm_param);

// Low-memory fp32 LSTM for targets without packed-matmul support (RISCV): weights are
// consumed as stored ([4*hidden, deep] row-major, read via transB) and no packed copies
// are made. Supports any batch >= 1, unidirectional only (the coder rejects other forms).
// Workspace layout (buffer[0..2], allocated by the coder):
//   buffer[0] float [seq * batch * 4*hidden]  input x weight_i gates (one-shot)
//   buffer[1] float [batch * 4*hidden]        hidden x weight_h gates (per timestep)
//   buffer[2] float [2*hidden]                per-batch cell/hidden staging temp
void LstmLowMemory(float *output, float *input, const float *weight_i, const float *weight_h, const float *input_bias,
                   const float *state_bias, float *hidden_state, float *cell_state, float *buffer[C9NUM],
                   const LstmParameter *lstm_param);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_FP32_LSTM_FP32_LOW_MEMORY_H_
