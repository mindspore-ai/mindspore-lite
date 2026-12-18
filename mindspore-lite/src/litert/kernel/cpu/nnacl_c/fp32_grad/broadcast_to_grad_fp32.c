/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include "nnacl_c/fp32_grad/broadcast_to_grad_fp32.h"
#include <stdint.h>
#include <string.h>
#include "nnacl_c/op_base.h"

void BroadcastToGradFp32(const float *dy, float *dx, const int *input_shape, const int *output_shape, int input_rank,
                         int output_rank) {
  int64_t input_elements = 1;
  int64_t output_elements = 1;
  int64_t input_strides[MAX_SHAPE_SIZE] = {0};
  for (int axis = 0; axis < input_rank; ++axis) {
    input_elements *= input_shape[axis];
  }
  for (int axis = 0; axis < output_rank; ++axis) {
    output_elements *= output_shape[axis];
  }
  if (input_rank == 0) {
    float sum = 0.0f;
    for (int64_t index = 0; index < output_elements; ++index) {
      sum += dy[index];
    }
    dx[0] = sum;
    return;
  }
  input_strides[input_rank - 1] = 1;
  for (int axis = input_rank - 2; axis >= 0; --axis) {
    input_strides[axis] = input_strides[axis + 1] * input_shape[axis + 1];
  }

  memset(dx, 0, (size_t)input_elements * sizeof(float));
  const int rank_offset = output_rank - input_rank;
  for (int64_t output_index = 0; output_index < output_elements; ++output_index) {
    int64_t remaining = output_index;
    int64_t input_index = 0;
    for (int axis = output_rank - 1; axis >= 0; --axis) {
      const int coordinate = (int)(remaining % output_shape[axis]);
      remaining /= output_shape[axis];
      const int input_axis = axis - rank_offset;
      if (input_axis >= 0 && input_shape[input_axis] != 1) {
        input_index += (int64_t)coordinate * input_strides[input_axis];
      }
    }
    dx[input_index] += dy[output_index];
  }
}
