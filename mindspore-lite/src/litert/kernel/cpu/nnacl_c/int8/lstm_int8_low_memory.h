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

// Single-batch INT8 LSTM. Each step reuses the same five distinct buffers, independent of sequence length.
// For H = hidden_size_, the caller supplies 68 * H bytes of scratch space, excluding the cell state.
//   buffer[0] int32 [4 * H]  input gate accumulators
//   buffer[1] int32 [4 * H]  recurrent gate accumulators
//   buffer[2] float [4 * H]  gate pre-activations, then the hidden state before quantization
//   buffer[3] float [4 * H]  activated IOFC gates
//   buffer[4] float [H]      tanh of the cell state
void LstmLowMemorySingleBatchInt8(const int8_t *input, int8_t *output, float **buffer, const int8_t *weight_i,
                                  const int8_t *weight_h, const float *input_bias, const float *state_bias,
                                  int8_t *hidden_state, float *cell_state, const LstmInferParameter *infer_param);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_INT8_LSTM_INT8_LOW_MEMORY_H_
