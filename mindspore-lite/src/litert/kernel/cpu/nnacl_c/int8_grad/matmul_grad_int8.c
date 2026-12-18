/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/matmul_grad_int8.h"

void MatMulGradInt8Ex(const int8_t *x, const int8_t *weight, const float *dy, float *dx, float *dw, float *db,
                      const float *effective_scale, const int32_t *weight_zp, int input_zp, int batch, int input_size,
                      int output_size, int weight_transposed) {
  if (dx != 0) {
    for (int i = 0; i < batch * input_size; ++i) {
      dx[i] = 0.0f;
    }
  }
  if (dw != 0) {
    for (int i = 0; i < input_size * output_size; ++i) {
      dw[i] = 0.0f;
    }
  }
  if (db != 0) {
    for (int i = 0; i < output_size; ++i) {
      db[i] = 0.0f;
    }
  }
  for (int row = 0; row < batch; ++row) {
    for (int out = 0; out < output_size; ++out) {
      const float dacc = dy[row * output_size + out] * effective_scale[out];
      if (db != 0) {
        db[out] += dacc;
      }
      for (int deep = 0; deep < input_size; ++deep) {
        const int x_index = row * input_size + deep;
        const int weight_index = weight_transposed ? out * input_size + deep : deep * output_size + out;
        if (dx != 0) {
          const int zero_point = weight_zp == 0 ? 0 : weight_zp[out];
          dx[x_index] += dacc * (float)((int)weight[weight_index] - zero_point);
        }
        if (dw != 0) {
          dw[weight_index] += dacc * (float)((int)x[x_index] - input_zp);
        }
      }
    }
  }
}

void MatMulGradInt8(const int8_t *x, const int8_t *weight, const float *dy, float *dx, float *dw, float *db,
                    const float *effective_scale, int input_zp, int batch, int input_size, int output_size,
                    int weight_transposed) {
  MatMulGradInt8Ex(x, weight, dy, dx, dw, db, effective_scale, 0, input_zp, batch, input_size, output_size,
                   weight_transposed);
}
