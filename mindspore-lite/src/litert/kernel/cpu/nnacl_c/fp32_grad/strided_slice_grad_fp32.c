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
#include "nnacl_c/fp32_grad/strided_slice_grad_fp32.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

void StridedSliceGradFp32(const float *dy, float *dx, const int32_t *input_shape, const int32_t *output_shape,
                          const int32_t *begins, const int32_t *strides, int rank) {
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    input_elements *= (size_t)input_shape[axis];
    output_elements *= (size_t)output_shape[axis];
  }

  (void)memset(dx, 0, input_elements * sizeof(float));
  for (size_t output_offset = 0; output_offset < output_elements; ++output_offset) {
    size_t remaining = output_offset;
    size_t input_offset = 0;
    size_t input_stride = 1;
    for (int axis = rank - 1; axis >= 0; --axis) {
      const size_t output_coordinate = remaining % (size_t)output_shape[axis];
      remaining /= (size_t)output_shape[axis];
      const int64_t input_coordinate = (int64_t)begins[axis] + (int64_t)output_coordinate * strides[axis];
      if (input_coordinate < 0 || input_coordinate >= input_shape[axis]) {
        return;
      }
      input_offset += (size_t)input_coordinate * input_stride;
      input_stride *= (size_t)input_shape[axis];
    }
    dx[input_offset] += dy[output_offset];
  }
}
