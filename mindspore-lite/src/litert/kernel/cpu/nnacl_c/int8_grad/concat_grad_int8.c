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
#include "nnacl_c/int8_grad/concat_grad_int8.h"
#include <stdint.h>
#include <string.h>

void ConcatGradInt8Slice(const float *dy, float *dx, size_t outer_size, size_t axis_size, size_t inner_size,
                         size_t offset_axis_size, size_t output_axis_size, float scale) {
  if (dy == NULL || dx == NULL || offset_axis_size > output_axis_size ||
      axis_size > output_axis_size - offset_axis_size || inner_size == 0 || output_axis_size == 0 ||
      output_axis_size > SIZE_MAX / inner_size ||
      outer_size > SIZE_MAX / sizeof(float) / (output_axis_size * inner_size)) {
    return;
  }
  const size_t in_block = axis_size * inner_size;
  const size_t output_block = output_axis_size * inner_size;
  const size_t dy_offset = offset_axis_size * inner_size;

  for (size_t outer = 0; outer < outer_size; ++outer) {
    const float *src = dy + outer * output_block + dy_offset;
    float *dst = dx + outer * in_block;
    if (scale == 1.0f) {
      (void)memcpy(dst, src, in_block * sizeof(float));
    } else {
      for (size_t i = 0; i < in_block; ++i) {
        dst[i] = src[i] * scale;
      }
    }
  }
}
