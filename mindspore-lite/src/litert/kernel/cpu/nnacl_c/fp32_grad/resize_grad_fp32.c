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
#include "nnacl_c/fp32_grad/resize_grad_fp32.h"
#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
static float ResizeCoordinate(int out_index, int in_size, int out_size, int mode) {
  if (mode == 1) return out_size > 1 ? (float)out_index * (float)(in_size - 1) / (float)(out_size - 1) : 0.0f;
  if (mode == 2) {
    float value = ((float)out_index + 0.5f) * (float)in_size / (float)out_size - 0.5f;
    return value < 0.0f ? 0.0f : value;
  }
  return (float)out_index * (float)in_size / (float)out_size;
}
static float ResizeNearestCoordinate(int out_index, int in_size, int out_size, int mode, int nearest_mode) {
  if (mode == 2 && nearest_mode == 0) {
    const float value = ((float)out_index + 0.5f) * (float)in_size / (float)out_size;
    return value < 0.0f ? 0.0f : value;
  }
  return ResizeCoordinate(out_index, in_size, out_size, mode);
}
static int ResizeNearest(float value, int align_corners, int nearest_mode) {
  int index;
  if (nearest_mode == 1)
    index = (int)floorf(value + 0.5f - 1e-7f);
  else if (nearest_mode == 2)
    index = (int)floorf(value + 0.5f + 1e-7f);
  else if (nearest_mode == 4)
    index = (int)ceilf(value);
  else if (nearest_mode == 0 && align_corners)
    index = (int)roundf(value);
  else
    index = (int)floorf(value);
  return index;
}
static int ResizeClamp(int value, int limit) { return value < 0 ? 0 : (value >= limit ? limit - 1 : value); }
static int ResizeGradSize(const int *shape) {
  int count = 1;
  for (int i = 0; i < 4; ++i) {
    if (shape[i] <= 0 || shape[i] > INT_MAX / count) {
      return 0;
    }
    count *= shape[i];
  }
  return (size_t)count <= SIZE_MAX / sizeof(float) ? count : 0;
}
static int ResizeGradShapesMatch(const int *in, const int *out) {
  return in != NULL && out != NULL && in[0] == out[0] && in[3] == out[3];
}

int ResizeGradFp32(const float *dy, float *dx, const int *input_shape, const int *output_shape, int method,
                   int coordinate_transform_mode, int nearest_mode) {
  if (dy == NULL || dx == NULL || !ResizeGradShapesMatch(input_shape, output_shape)) return -1;
  int input_elements = ResizeGradSize(input_shape);
  int output_elements = ResizeGradSize(output_shape);
  if (input_elements == 0 || output_elements == 0) {
    return -1;
  }
  if (method != 0 && method != 1) return -1;
  const int batch = input_shape[0], in_h = input_shape[1], in_w = input_shape[2], channels = input_shape[3];
  const int out_h = output_shape[1], out_w = output_shape[2];
  uintptr_t src = (uintptr_t)dy;
  uintptr_t dst = (uintptr_t)dx;
  if (src <= dst ? dst - src < (size_t)output_elements * sizeof(float)
                 : src - dst < (size_t)input_elements * sizeof(float)) {
    return -1;
  }
  for (int i = 0; i < input_elements; ++i) dx[i] = 0.0f;
  for (int b = 0; b < batch; ++b) {
    for (int oy = 0; oy < out_h; ++oy) {
      float fy = ResizeCoordinate(oy, in_h, out_h, coordinate_transform_mode);
      if (method == 1) {
        fy = ResizeNearestCoordinate(oy, in_h, out_h, coordinate_transform_mode, nearest_mode);
        int iy = ResizeClamp(ResizeNearest(fy, coordinate_transform_mode == 1, nearest_mode), in_h);
        for (int ox = 0; ox < out_w; ++ox) {
          float fx = ResizeNearestCoordinate(ox, in_w, out_w, coordinate_transform_mode, nearest_mode);
          int ix = ResizeClamp(ResizeNearest(fx, coordinate_transform_mode == 1, nearest_mode), in_w);
          for (int c = 0; c < channels; ++c)
            dx[((b * in_h + iy) * in_w + ix) * channels + c] += dy[((b * out_h + oy) * out_w + ox) * channels + c];
        }
      } else {
        int y0 = (int)floorf(fy), y1 = y0 + 1;
        float wy = fy - (float)y0;
        y0 = ResizeClamp(y0, in_h);
        y1 = ResizeClamp(y1, in_h);
        for (int ox = 0; ox < out_w; ++ox) {
          float fx = ResizeCoordinate(ox, in_w, out_w, coordinate_transform_mode);
          int x0 = (int)floorf(fx), x1 = x0 + 1;
          float wx = fx - (float)x0;
          x0 = ResizeClamp(x0, in_w);
          x1 = ResizeClamp(x1, in_w);
          for (int c = 0; c < channels; ++c) {
            float value = dy[((b * out_h + oy) * out_w + ox) * channels + c];
            dx[((b * in_h + y0) * in_w + x0) * channels + c] += value * (1.0f - wy) * (1.0f - wx);
            dx[((b * in_h + y0) * in_w + x1) * channels + c] += value * (1.0f - wy) * wx;
            dx[((b * in_h + y1) * in_w + x0) * channels + c] += value * wy * (1.0f - wx);
            dx[((b * in_h + y1) * in_w + x1) * channels + c] += value * wy * wx;
          }
        }
      }
    }
  }
  return 0;
}
