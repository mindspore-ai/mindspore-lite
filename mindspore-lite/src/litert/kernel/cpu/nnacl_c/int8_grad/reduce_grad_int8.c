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
#include "nnacl_c/int8_grad/reduce_grad_int8.h"
int ReduceGradInt8(const float *dy, float *dx, const int *input_shape, const int *axes, int rank, int num_axes,
                   float scale) {
  if (dy == 0 || dx == 0 || dy == dx) return -1;
  int reduced[8] = {0};
  int input_elements = 1;
  for (int i = 0; i < rank; ++i) input_elements *= input_shape[i];
  for (int i = 0; i < num_axes; ++i) reduced[axes[i]] = 1;
  for (int input_offset = 0; input_offset < input_elements; ++input_offset) {
    int remaining = input_offset, output_offset = 0, output_stride = 1;
    for (int axis = rank - 1; axis >= 0; --axis) {
      int coordinate = remaining % input_shape[axis];
      remaining /= input_shape[axis];
      if (!reduced[axis]) {
        output_offset += coordinate * output_stride;
        output_stride *= input_shape[axis];
      }
    }
    dx[input_offset] = dy[output_offset] * scale;
  }
  return 0;
}
