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
#include <string.h>
#include "nnacl_c/fp32/activation_fp32.h"
#include "nnacl_c/fp32/arithmetic_fp32.h"
#include "nnacl_c/int8/matmul_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

// The gate matmul (input × weight_i and hidden × weight_h) emits its INT32 accumulator
// directly via MatmulInt8Acc32LowMemory (declared in matmul_int8.h, sibling of
// MatmulInt8LowMemory). Keeping the int32 accumulator avoids the requantize-to-int8
// step that would saturate the gate pre-activation; the caller dequantizes to fp32
// with the exact accumulator scale (act_scale * weight_scale).
void LstmLowMemorySingleBatchInt8(const int8_t *input, int8_t *output, float **buffer, const int8_t *weight_i,
                                  const int8_t *weight_h, const float *input_bias, const float *state_bias,
                                  int8_t *hidden_state, float *cell_state, const LstmInferParameter *infer_param) {
  int seq_len = infer_param->seq_len_;
  int input_size = infer_param->input_size_;
  int hidden = infer_param->hidden_size_;
  int gate_size = 4 * hidden;

  int32_t *gate_input_acc = (int32_t *)buffer[0];   // [seq * gate]
  int32_t *gate_hidden_acc = (int32_t *)buffer[1];  // [gate]
  float *gate_fp32 = buffer[2];                     // [gate]
  float *gates = buffer[3];                         // [0..gate) IOFC, [gate..2*gate) addend temp
  float *tanh_c_buf = buffer[4];

  // ─── Step 1: input × weight_i → int32 accumulator (one shot for all timesteps) ───
  // MatmulInt8Acc32LowMemory(input, weight_i, gate_input_acc, seq_len, gate_size,
  //     input_size, infer_param->input_act_zp, infer_param->input_filter_zp);

  MatmulInt8LowMemoryScaleOffset(input, weight_i, (int8_t *)gate_input_acc, seq_len, gate_size, input_size, NULL, 0,
                                 NULL, infer_param->input_act_zp, infer_param->input_filter_zp, true);

  // ─── Step 2: per-timestep loop ───
  for (int t = 0; t < seq_len; t++) {
    // 2a: hidden × weight_h → int32 accumulator
    // MatmulInt8Acc32LowMemory(hidden_state, weight_h, gate_hidden_acc, 1, gate_size, hidden,
    // infer_param->hidden_act_zp,
    //                          infer_param->hidden_filter_zp);

    MatmulInt8LowMemoryScaleOffset(hidden_state, weight_h, (int8_t *)gate_hidden_acc, 1, gate_size, hidden, NULL, 0,
                                   NULL, infer_param->hidden_act_zp, infer_param->hidden_filter_zp, true);

    // 2b: dequantize both accumulators to fp32 (each at its own acc_scale) and add the fp32 biases.
    int32_t *gate_in_t = gate_input_acc + (size_t)t * gate_size;
    for (int i = 0; i < gate_size; i++) {
      gate_fp32[i] = (float)gate_in_t[i] * infer_param->input_acc_scale + input_bias[i] +
                     (float)gate_hidden_acc[i] * infer_param->hidden_acc_scale + state_bias[i];
    }

    // 2c: activations. IOFC layout: i [0,h), o [h,2h), f [2h,3h), g [3h,4h).
    Sigmoid(gate_fp32 + 0 * hidden, hidden * 3, gates + 0 * hidden);  // i, o, f
    Tanh(gate_fp32 + 3 * hidden, hidden, gates + 3 * hidden);         // g

    // 2d: cell update  c = f * c_prev + i * g  (fp32)
    float *gi = gates + 0 * hidden;
    float *go = gates + 1 * hidden;
    float *gf = gates + 2 * hidden;
    float *gg = gates + 3 * hidden;
    for (int i = 0; i < hidden; i++) {
      cell_state[i] = gf[i] * cell_state[i] + gi[i] * gg[i];
    }

    // 2e: hidden update  h = o * tanh(c)  (fp32), then quantize to int8 for next iter + output Y.
    Tanh(cell_state, hidden, tanh_c_buf);
    float *h_fp32 = gate_fp32;  // reuse gate_fp32[0..h)
    for (int i = 0; i < hidden; i++) {
      h_fp32[i] = go[i] * tanh_c_buf[i];
    }
    DoQuantizeFp32ToInt8(h_fp32, hidden_state, infer_param->hidden_out_scale, infer_param->hidden_out_zp, hidden,
                         INT8_MIN, INT8_MAX);
    DoQuantizeFp32ToInt8(h_fp32, output + (size_t)t * hidden, infer_param->out_scale, infer_param->out_zp, hidden,
                         INT8_MIN, INT8_MAX);
  }
}
