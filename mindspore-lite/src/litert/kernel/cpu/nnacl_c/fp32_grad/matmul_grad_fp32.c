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
#include "nnacl_c/fp32_grad/matmul_grad_fp32.h"
#include <stddef.h>

static float MatMulGradValue(const float *output, const float *dy, int index, int apply_relu) {
  return apply_relu && output[index] <= 0.0f ? 0.0f : dy[index];
}

void MatMulGradFp32(const float *input, const float *weight, const float *output, const float *dy, float *dx, float *dw,
                    float *db, int batch, int input_size, int output_size, int weight_transposed, int apply_relu) {
  if (dx != NULL) {
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < input_size; ++i) {
        float sum = 0.0f;
        for (int o = 0; o < output_size; ++o) {
          const float grad = MatMulGradValue(output, dy, b * output_size + o, apply_relu);
          const int weight_index = weight_transposed ? o * input_size + i : i * output_size + o;
          sum += grad * weight[weight_index];
        }
        dx[b * input_size + i] = sum;
      }
    }
  }
  if (dw != NULL) {
    for (int o = 0; o < output_size; ++o) {
      for (int i = 0; i < input_size; ++i) {
        float sum = 0.0f;
        for (int b = 0; b < batch; ++b) {
          const float grad = MatMulGradValue(output, dy, b * output_size + o, apply_relu);
          sum += grad * input[b * input_size + i];
        }
        const int weight_index = weight_transposed ? o * input_size + i : i * output_size + o;
        dw[weight_index] = sum;
      }
    }
  }
  if (db != NULL) {
    for (int o = 0; o < output_size; ++o) {
      float sum = 0.0f;
      for (int b = 0; b < batch; ++b) {
        sum += MatMulGradValue(output, dy, b * output_size + o, apply_relu);
      }
      db[o] = sum;
    }
  }
}
