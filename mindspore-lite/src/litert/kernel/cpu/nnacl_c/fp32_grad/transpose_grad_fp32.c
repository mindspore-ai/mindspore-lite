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
#include "nnacl_c/fp32_grad/transpose_grad_fp32.h"

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "nnacl_c/transpose_parameter.h"

static const int kPreviousStrideAxisOffset = 2;

void TransposeGradFp32(const float *dy, float *dx, const int32_t *input_shape, const int32_t *perm, int rank) {
  int32_t inverse_perm[MAX_TRANSPOSE_DIM_SIZE] = {0};
  int32_t output_shape[MAX_TRANSPOSE_DIM_SIZE] = {0};
  size_t input_strides[MAX_TRANSPOSE_DIM_SIZE] = {0};
  size_t output_strides[MAX_TRANSPOSE_DIM_SIZE] = {0};
  bool identity = true;
  for (int axis = 0; axis < rank; ++axis) {
    inverse_perm[perm[axis]] = axis;
    output_shape[axis] = input_shape[perm[axis]];
    identity = identity && perm[axis] == axis;
  }

  input_strides[rank - 1] = 1;
  output_strides[rank - 1] = 1;
  for (int axis = rank - kPreviousStrideAxisOffset; axis >= 0; --axis) {
    input_strides[axis] = input_strides[axis + 1] * (size_t)input_shape[axis + 1];
    output_strides[axis] = output_strides[axis + 1] * (size_t)output_shape[axis + 1];
  }
  const size_t element_count = input_strides[0] * (size_t)input_shape[0];
  const size_t bytes = element_count * sizeof(float);
  if (identity) {
    (void)memmove(dx, dy, bytes);
    return;
  }

  for (size_t dx_index = 0; dx_index < element_count; ++dx_index) {
    size_t remainder = dx_index;
    size_t dy_index = 0;
    for (int input_axis = 0; input_axis < rank; ++input_axis) {
      const size_t coordinate = remainder / input_strides[input_axis];
      remainder %= input_strides[input_axis];
      dy_index += coordinate * output_strides[inverse_perm[input_axis]];
    }
    dx[dx_index] = dy[dy_index];
  }
}
