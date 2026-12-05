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

#include <string.h>
#include "nnacl_c/fp32/lstm_fp32_low_memory.h"
#include "nnacl_c/fp32/activation_fp32.h"
#include "nnacl_c/fp32/arithmetic_fp32.h"
#include "nnacl_c/fp32/matmul_fp32.h"

void LstmLowMemorySingleBatch(float *output, float *input, const float *weight_i, const float *weight_h,
                              const float *input_bias, const float *state_bias, float *hidden_state, float *cell_state,
                              float *buffer[C9NUM], const LstmParameter *lstm_param) {
  int hidden = lstm_param->hidden_size_;
  int seq_len = lstm_param->seq_len_;
  int input_size = lstm_param->input_size_;

  // 1. input * weight_i^T -> buffer[0]: [seq_len, 4*hidden]
  // weight_i is stored as [4*hidden, input_size] (ONNX row-major), so transB=false
  // lets the matmul read it as [col, deep] directly.
  MatmulLowMemory(input, weight_i, buffer[0], input_bias, ActType_No, input_size, seq_len, 4 * hidden, false, true);

  // 2. per-timestep loop
  for (int t = 0; t < seq_len; t++) {
    // 3. hidden_state * weight_h^T -> buffer[1]: [1, 4*hidden]
    MatmulLowMemory(hidden_state, weight_h, buffer[1], state_bias, ActType_No, hidden, 1, 4 * hidden, false, true);

    // 4. gate = buffer[0][t] + buffer[1]
    float *buffer_t = buffer[0] + (size_t)t * hidden * 4;
    ElementAdd(buffer_t, buffer[1], buffer[1], 4 * hidden);

    // 5. activations (IOFC layout): i, o, f = sigmoid; g = tanh
    Sigmoid(buffer[1] + 0 * hidden, hidden * 3, buffer[1] + 0 * hidden);
    Tanh(buffer[1] + 3 * hidden, hidden, buffer[1] + 3 * hidden);

    // 6. cell state update: c = f * c_prev + i * g
    ElementMul(buffer[1] + 2 * hidden, cell_state, buffer[2], hidden);
    ElementMul(buffer[1] + 0 * hidden, buffer[1] + 3 * hidden, buffer[2] + hidden, hidden);
    ElementAdd(buffer[2], buffer[2] + hidden, cell_state, hidden);

    // 7. hidden state: h = o * tanh(c)
    Tanh(cell_state, hidden, buffer[2]);
    ElementMul(buffer[1] + 1 * hidden, buffer[2], hidden_state, hidden);
    memcpy(output + (size_t)t * hidden, hidden_state, (size_t)hidden * sizeof(float));
  }
}

// One batch's timestep update on the interleaved IOFC gate slice [gate, gate +
// 4*hidden): i,o,f = sigmoid and g = tanh; c = f*c + i*g; h = o*tanh(c). The
// temp-based cell update keeps the arithmetic order of the single-batch version
// this kernel replaced.
static void LstmLowMemoryStep(float *gate, float *hidden_state, float *cell_state, int hidden, float *tmp) {
  /* activations (IOFC layout): i, o, f = sigmoid; g = tanh */
  Sigmoid(gate, hidden * C3NUM, gate);
  Tanh(gate + C3NUM * hidden, hidden, gate + C3NUM * hidden);

  /* cell state update: c = f * c_prev + i * g */
  ElementMul(gate + C2NUM * hidden, cell_state, tmp, hidden);
  ElementMul(gate, gate + C3NUM * hidden, tmp + hidden, hidden);
  ElementAdd(tmp, tmp + hidden, cell_state, hidden);

  /* hidden state: h = o * tanh(c) */
  Tanh(cell_state, hidden, tmp);
  ElementMul(gate + hidden, tmp, hidden_state, hidden);
}

void LstmLowMemory(float *output, float *input, const float *weight_i, const float *weight_h, const float *input_bias,
                   const float *state_bias, float *hidden_state, float *cell_state, float *buffer[C9NUM],
                   const LstmParameter *lstm_param) {
  int hidden = lstm_param->hidden_size_;
  int seq_len = lstm_param->seq_len_;
  int batch = lstm_param->batch_;
  int input_size = lstm_param->input_size_;
  int gate_size = 4 * hidden;

  // 1. input * weight_i^T -> buffer[0]: [seq_len * batch, 4*hidden]
  // weight_i is stored as [4*hidden, input_size] (ONNX row-major), so
  // transB=true lets the matmul read it as [col, deep] directly.
  MatmulLowMemory(input, weight_i, buffer[0], input_bias, ActType_No, input_size, seq_len * batch, gate_size, false,
                  true);

  // 2. per-timestep loop
  for (int t = 0; t < seq_len; t++) {
    // 3. hidden_state * weight_h^T -> buffer[1]: [batch, 4*hidden]
    MatmulLowMemory(hidden_state, weight_h, buffer[1], state_bias, ActType_No, hidden, batch, gate_size, false, true);

    // 4. gate = buffer[0][t] + buffer[1]  (both [batch, 4*hidden])
    float *gate_t = buffer[0] + (size_t)t * batch * gate_size;
    ElementAdd(gate_t, buffer[1], buffer[1], batch * gate_size);

    // 5..7. activations, cell/hidden update per batch, staged through
    // buffer[2]
    for (int b = 0; b < batch; b++) {
      LstmLowMemoryStep(buffer[1] + (size_t)b * gate_size, hidden_state + (size_t)b * hidden,
                        cell_state + (size_t)b * hidden, hidden, buffer[C2NUM]);
    }
    (void)memcpy(output + (size_t)t * lstm_param->output_step_, hidden_state, (size_t)batch * hidden * sizeof(float));
  }
}
