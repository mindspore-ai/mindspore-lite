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
#include "nnacl_c/int8_grad/pow_grad_int8.h"
#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
static int PowGradInt8Index(const int *out_shape, const int *in_shape, int rank, int out_offset) {
  int coords[8] = {0};
  int index = 0;
  int stride = 1;
  int remaining = out_offset;
  for (int axis = rank - 1; axis >= 0; --axis) {
    coords[axis] = remaining % out_shape[axis];
    remaining /= out_shape[axis];
  }
  for (int axis = rank - 1; axis >= 0; --axis) {
    int coordinate = in_shape[axis] == 1 ? 0 : coords[axis];
    index += coordinate * stride;
    stride *= in_shape[axis];
  }
  return index;
}
static int PowGradOverlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
  uintptr_t lhs = (uintptr_t)a;
  uintptr_t rhs = (uintptr_t)b;
  return lhs <= rhs ? rhs - lhs < a_bytes : lhs - rhs < b_bytes;
}

static int PowGradElements(const int *shape, int rank, const int *out) {
  int total = 1;
  for (int i = 0; i < rank; ++i) {
    if (shape[i] <= 0 || shape[i] > INT_MAX / total || (shape[i] != 1 && shape[i] != out[i])) {
      return 0;
    }
    total *= shape[i];
  }
  return (size_t)total <= SIZE_MAX / sizeof(float) ? total : 0;
}

static int PowGradInvalidOutput(const float *gradient, size_t bytes, const float *dy, const int8_t *x,
                                const int8_t *exponent, const int8_t *y, size_t nx, size_t ne, size_t ny) {
  return PowGradOverlap(gradient, bytes, dy, ny * sizeof(float)) ||
         PowGradOverlap(gradient, bytes, x, nx * sizeof(int8_t)) ||
         PowGradOverlap(gradient, bytes, exponent, ne * sizeof(int8_t)) ||
         (y != NULL && PowGradOverlap(gradient, bytes, y, ny * sizeof(int8_t)));
}

static int PowGradCheckTargets(const float *dy, const int8_t *x, const int8_t *exponent, const int8_t *y,
                               const float *dx, const float *de, size_t nx, size_t ne, size_t ny) {
  if (nx == 0 || ne == 0 || ny == 0 || PowGradInvalidOutput(dx, nx * sizeof(float), dy, x, exponent, y, nx, ne, ny)) {
    return -1;
  }
  if (de != NULL && (PowGradOverlap(dx, nx * sizeof(float), de, ne * sizeof(float)) ||
                     PowGradInvalidOutput(de, ne * sizeof(float), dy, x, exponent, y, nx, ne, ny))) {
    return -1;
  }
  return 0;
}

static int PowGradValidInputs(const float *dy, const int8_t *x, const int8_t *exponent, const float *dx, const int *xs,
                              const int *es, const int *ys, int rank) {
  return dy != NULL && x != NULL && exponent != NULL && dx != NULL && xs != NULL && es != NULL && ys != NULL &&
         rank > 0 && rank <= 8;
}

int PowGradInt8Ex(const float *dy, const int8_t *x, const int8_t *exponent, const int8_t *y, float *dx,
                  float *d_exponent, const int *x_shape, const int *exponent_shape, const int *output_shape, int rank,
                  int exponent_const, float input_scale, float exponent_scale, float output_scale, int input_zero_point,
                  int exponent_zero_point, int output_zero_point, float scale, float shift) {
  if (!PowGradValidInputs(dy, x, exponent, dx, x_shape, exponent_shape, output_shape, rank) ||
      (!exponent_const && d_exponent == NULL) ||
      !(input_scale > 0.0f && exponent_scale > 0.0f && output_scale > 0.0f)) {
    return -1;
  }
  int x_elements = PowGradElements(x_shape, rank, output_shape);
  int exponent_elements = PowGradElements(exponent_shape, rank, output_shape);
  int output_elements = PowGradElements(output_shape, rank, output_shape);
  if (PowGradCheckTargets(dy, x, exponent, y, dx, exponent_const ? NULL : d_exponent, x_elements, exponent_elements,
                          output_elements) != 0) {
    return -1;
  }
  for (int i = 0; i < x_elements; ++i) {
    dx[i] = 0.0f;
  }
  if (!exponent_const) {
    for (int i = 0; i < exponent_elements; ++i) {
      d_exponent[i] = 0.0f;
    }
  }
  const float x_ratio = input_scale / output_scale;
  const float exponent_ratio = exponent_scale / output_scale;
  for (int out = 0; out < output_elements; ++out) {
    int x_index = PowGradInt8Index(output_shape, x_shape, rank, out);
    int exponent_index = PowGradInt8Index(output_shape, exponent_shape, rank, out);
    float base = input_scale * ((float)x[x_index] - (float)input_zero_point) * scale + shift;
    float exp_value = exponent_scale * ((float)exponent[exponent_index] - (float)exponent_zero_point);
    float output_value = y == NULL ? powf(base, exp_value) : output_scale * ((float)y[out] - (float)output_zero_point);
    dx[x_index] += dy[out] * exp_value * scale * powf(base, exp_value - 1.0f) * x_ratio;
    if (!exponent_const) d_exponent[exponent_index] += dy[out] * output_value * logf(base) * exponent_ratio;
  }
  return 0;
}

int PowGradInt8(const float *dy, const int8_t *x, const int8_t *exponent, float *dx, float *d_exponent,
                const int *x_shape, const int *exponent_shape, const int *output_shape, int rank, int input_zero_point,
                float input_scale, int exponent_zero_point, float exponent_scale, float output_scale,
                int output_zero_point, float shift) {
  return PowGradInt8Ex(dy, x, exponent, NULL, dx, d_exponent, x_shape, exponent_shape, output_shape, rank,
                       d_exponent == NULL, input_scale, exponent_scale, output_scale, input_zero_point,
                       exponent_zero_point, output_zero_point, 1.0f, shift);
}
