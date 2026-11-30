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

#include "nnacl_c/fp32/reverse_fp32.h"
#include <string.h>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/nnacl_utils.h"

int Reverse(const float *input, float *output, size_t elem_size, int32_t *index) {
  for (size_t i = 0; i < elem_size; i++) {
    NNACL_ASSERT(index[i] >= 0);
    output[index[i]] = input[i];
  }
  return NNACL_OK;
}

void DoReverseFp32(const float *input, float *output, int elem_size, const int *shape, int shape_size, const int *axis,
                   int num_axis) {
  int strides[REVERSE_SHAPE_MAX_SIZE];
  int in_count[REVERSE_SHAPE_MAX_SIZE];
  int out_count[REVERSE_SHAPE_MAX_SIZE];

  // compute strides, in_count, out_count for each reversed axis
  for (int i = 0; i < num_axis; i++) {
    int a = axis[i];
    strides[i] = 1;
    for (int j = a + 1; j < shape_size; j++) {
      strides[i] *= shape[j];
    }
    in_count[i] = shape[a];
    out_count[i] = 1;
    for (int j = 0; j < a; j++) {
      out_count[i] *= shape[j];
    }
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
