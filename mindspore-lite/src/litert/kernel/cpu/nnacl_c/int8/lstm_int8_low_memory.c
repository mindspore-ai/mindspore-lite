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

#include "nnacl_c/int8/lstm_int8_low_memory.h"
#include <stddef.h>
#include "nnacl_c/fp32/activation_fp32.h"
#include "nnacl_c/int8/matmul_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

void LstmLowMemorySingleBatchInt8(const int8_t *input, int8_t *output, float **buffer, const int8_t *weight_i,
                                  const int8_t *weight_h, const float *input_bias, const float *state_bias,
                                  int8_t *hidden_state, float *cell_state, const LstmInferParameter *infer_param) {
  const int seq_len = infer_param->seq_len_;
  const int input_size = infer_param->input_size_;
  const int hidden = infer_param->hidden_size_;
  const int gate_size = C4NUM * hidden;

  // The first two untyped workspace addresses hold int32 accumulators.
  void *input_workspace = buffer[0];
  void *hidden_workspace = buffer[1];
  int32_t *gate_input_acc = input_workspace;
  int32_t *gate_hidden_acc = hidden_workspace;
  float *gate_fp32 = buffer[2];
  float *gates = buffer[3];
  float *tanh_c_buf = buffer[4];

  for (int t = 0; t < seq_len; t++) {
    // A null multiplier requests int32 accumulators. Keep the two scales separate until dequantization.
    const int8_t *input_t = input + (size_t)t * input_size;
    MatmulInt8LowMemoryScaleOffset(input_t, weight_i, (int8_t *)gate_input_acc, 1, gate_size, input_size, NULL, 0, NULL,
                                   infer_param->input_act_zp, infer_param->input_filter_zp, true);
    MatmulInt8LowMemoryScaleOffset(hidden_state, weight_h, (int8_t *)gate_hidden_acc, 1, gate_size, hidden, NULL, 0,
                                   NULL, infer_param->hidden_act_zp, infer_param->hidden_filter_zp, true);

    for (int i = 0; i < gate_size; i++) {
      gate_fp32[i] = (float)gate_input_acc[i] * infer_param->input_acc_scale + input_bias[i] +
                     (float)gate_hidden_acc[i] * infer_param->hidden_acc_scale + state_bias[i];
    }

    // IOFC layout: input, output, forget, cell candidate.
    Sigmoid(gate_fp32, hidden * C3NUM, gates);
    Tanh(gate_fp32 + C3NUM * hidden, hidden, gates + C3NUM * hidden);

    const float *gi = gates;
    const float *go = gates + hidden;
    const float *gf = gates + C2NUM * hidden;
    const float *gg = gates + C3NUM * hidden;
    for (int i = 0; i < hidden; i++) {
      cell_state[i] = gf[i] * cell_state[i] + gi[i] * gg[i];
    }

    // The gate pre-activation storage is free to hold the new hidden state.
    Tanh(cell_state, hidden, tanh_c_buf);
    float *h_fp32 = gate_fp32;
    for (int i = 0; i < hidden; i++) {
      h_fp32[i] = go[i] * tanh_c_buf[i];
    }
    DoQuantizeFp32ToInt8(h_fp32, hidden_state, infer_param->hidden_out_scale, infer_param->hidden_out_zp, hidden,
                         INT8_MIN, INT8_MAX);
    DoQuantizeFp32ToInt8(h_fp32, output + (size_t)t * hidden, infer_param->out_scale, infer_param->out_zp, hidden,
                         INT8_MIN, INT8_MAX);
  }
}
