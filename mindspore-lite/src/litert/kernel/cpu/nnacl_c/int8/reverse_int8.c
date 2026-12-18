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

#include "nnacl_c/int8/reverse_int8.h"
#include "nnacl_c/reverse_parameter.h"
#include "nnacl_c/errorcode.h"

void DoReverseInt8(const int8_t *input, int8_t *output, int elem_size, const int *shape, int shape_size,
                   const int *axis, int num_axis) {
  if (input == NULL || output == NULL || shape == NULL || axis == NULL || elem_size <= 0 || shape_size <= 0 ||
      num_axis <= 0 || num_axis > REVERSE_SHAPE_MAX_SIZE) {
    return;
  }
  int strides[REVERSE_SHAPE_MAX_SIZE];
  int in_count[REVERSE_SHAPE_MAX_SIZE];

  // compute strides and in_count for each reversed axis
  for (int i = 0; i < num_axis; i++) {
    int a = axis[i];
    if (a < 0 || a >= shape_size || shape[a] <= 0) {
      return;
    }
    strides[i] = 1;
    for (int j = a + 1; j < shape_size; j++) {
      if (shape[j] <= 0) {
        return;
      }
      strides[i] *= shape[j];
    }
    in_count[i] = shape[a];
  }

  // compute reversed position for each element and copy
  for (int i = 0; i < elem_size; i++) {
    int tmp = i;
    for (int j = 0; j < num_axis; j++) {
      int C = in_count[j];
      int out = tmp / (C * strides[j]);
      int in = tmp / strides[j] - out * C;
      int m = tmp % strides[j];
      tmp = out * C * strides[j] + strides[j] * (C - 1 - in) + m;
    }
    output[tmp] = input[i];
  }
}
