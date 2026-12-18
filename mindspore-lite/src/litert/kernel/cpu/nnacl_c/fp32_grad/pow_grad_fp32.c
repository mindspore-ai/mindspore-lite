/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/fp32_grad/pow_grad_fp32.h"
#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>

static int PowGradIndex(const int *out_shape, const int *in_shape, int rank, int out_offset) {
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

static int PowGradInvalidOutput(const float *gradient, size_t bytes, const float *dy, const float *x,
                                const float *exponent, const float *y, size_t nx, size_t ne, size_t ny) {
  return PowGradOverlap(gradient, bytes, dy, ny * sizeof(float)) ||
         PowGradOverlap(gradient, bytes, x, nx * sizeof(float)) ||
         PowGradOverlap(gradient, bytes, exponent, ne * sizeof(float)) ||
         (y != NULL && PowGradOverlap(gradient, bytes, y, ny * sizeof(float)));
}

static int PowGradCheckTargets(const float *dy, const float *x, const float *exponent, const float *y, const float *dx,
                               const float *de, size_t nx, size_t ne, size_t ny) {
  if (nx == 0 || ne == 0 || ny == 0 || PowGradInvalidOutput(dx, nx * sizeof(float), dy, x, exponent, y, nx, ne, ny)) {
    return -1;
  }
  if (de != NULL && (PowGradOverlap(dx, nx * sizeof(float), de, ne * sizeof(float)) ||
                     PowGradInvalidOutput(de, ne * sizeof(float), dy, x, exponent, y, nx, ne, ny))) {
    return -1;
  }
  return 0;
}

static int PowGradValidInputs(const float *dy, const float *x, const float *exponent, const float *dx, const int *xs,
                              const int *es, const int *ys, int rank) {
  return dy != NULL && x != NULL && exponent != NULL && dx != NULL && xs != NULL && es != NULL && ys != NULL &&
         rank > 0 && rank <= 8;
}

int PowGradFp32Ex(const float *dy, const float *x, const float *exponent, const float *y, float *dx, float *d_exponent,
                  const int *x_shape, const int *exponent_shape, const int *output_shape, int rank, int exponent_const,
                  float scale, float shift) {
  if (!PowGradValidInputs(dy, x, exponent, dx, x_shape, exponent_shape, output_shape, rank) ||
      (!exponent_const && d_exponent == NULL) || y == NULL) {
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
  for (int out = 0; out < output_elements; ++out) {
    const int x_index = PowGradIndex(output_shape, x_shape, rank, out);
    const int exponent_index = PowGradIndex(output_shape, exponent_shape, rank, out);
    const float base = scale * x[x_index] + shift;
    const float exp_value = exponent[exponent_index];
    const float dy_value = dy[out];
    dx[x_index] += dy_value * exp_value * scale * powf(base, exp_value - 1.0f);
    if (!exponent_const) {
      d_exponent[exponent_index] += dy_value * y[out] * logf(base);
    }
  }
  return 0;
}

int PowGradFp32(const float *dy, const float *x, const float *exponent, const float *y, float *dx, float *d_exponent,
                const int *x_shape, const int *exponent_shape, const int *output_shape, int rank, float scale,
                float shift) {
  return PowGradFp32Ex(dy, x, exponent, y, dx, d_exponent, x_shape, exponent_shape, output_shape, rank,
                       d_exponent == NULL, scale, shift);
}
