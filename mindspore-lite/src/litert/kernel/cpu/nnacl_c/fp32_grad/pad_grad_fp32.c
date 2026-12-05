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
#include "nnacl_c/fp32_grad/pad_grad_fp32.h"

#include <stddef.h>
#include <stdint.h>

static const int kPaddingValuesPerDimension = 2;

void PadGradFp32(const float *dy, float *dx, const int32_t *input_shape, const int32_t *output_shape,
                 const int32_t *paddings, int rank) {
  size_t input_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    input_elements *= (size_t)input_shape[axis];
  }

  for (size_t input_offset = 0; input_offset < input_elements; ++input_offset) {
    size_t remaining = input_offset;
    size_t output_offset = 0;
    size_t output_stride = 1;
    for (int axis = rank - 1; axis >= 0; --axis) {
      const size_t input_coordinate = remaining % (size_t)input_shape[axis];
      remaining /= (size_t)input_shape[axis];
      const size_t output_coordinate = input_coordinate + (size_t)paddings[kPaddingValuesPerDimension * axis];
      output_offset += output_coordinate * output_stride;
      output_stride *= (size_t)output_shape[axis];
    }
    dx[input_offset] = dy[output_offset];
  }
}
