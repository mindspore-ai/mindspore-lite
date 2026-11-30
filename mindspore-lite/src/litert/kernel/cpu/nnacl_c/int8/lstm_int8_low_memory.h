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

#ifndef MINDSPORE_NNACL_INT8_LSTM_INT8_LOW_MEMORY_H_
#define MINDSPORE_NNACL_INT8_LSTM_INT8_LOW_MEMORY_H_

#include "nnacl_c/lstm_parameter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Full INT8 LSTM (single batch, low-memory: no weight packing).
// Hybrid design: the two gate matmuls run in INT8 (cheap) but emit their INT32
// accumulators directly. The accumulators are dequantized to FP32 with the
// exact accumulator scale (act_scale * weight_scale), so sigmoid/tanh/cell
// updates run in FP32 with NO requantize-to-int8 step in between. This avoids
// the gate-pre-activation saturation that an int8-output matmul would suffer
// (the gate range is not known at conversion time, so any int8 output scale is
// a guess).
// All arguments are bundled into LstmLowMemoryArgs to keep the call site small —
// the function previously took 18 parameters, which inflated the per-call
// instruction sequence on RISC-V (each argument beyond a0-a7 is spilled to the
// stack). The generated C code from the micro coder also shrinks substantially.

// Workspace layout (buffer[0..4], all distinct, allocated by the coder; the zp
// compensation is folded into the per-element dot product, so no a_sums/b_sums
// buffers are needed):
//   buffer[0] int32 [seq * 4*hidden]   input × weight_i accumulator (one-shot)
//   buffer[1] int32 [4*hidden]         hidden × weight_h accumulator (per timestep)
//   buffer[2] float [4*hidden]         gate pre-activation (sum of both matmuls + biases), fp32
//   buffer[3] float [8*hidden]         gate outputs IOFC [0..4h) + addend temp [4h..8h)
//   buffer[4] float [hidden]           tanh(c) staging
void LstmLowMemorySingleBatchInt8(const int8_t *input, int8_t *output, float **buffer, const int8_t *weight_i,
                                  const int8_t *weight_h, const float *input_bias, const float *state_bias,
                                  int8_t *hidden_state, float *cell_state, const LstmInferParameter *infer_param);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_INT8_LSTM_INT8_LOW_MEMORY_H_
