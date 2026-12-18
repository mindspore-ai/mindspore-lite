/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/matmul_grad_int8.h"

void MatMulGradInt8(const int8_t *x, const int8_t *weight, const float *dy, float *dx, float *dw, float *db,
                    const float *effective_scale, int input_zp, int batch, int input_size, int output_size,
                    int weight_transposed) {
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
          dx[x_index] += dacc * (float)weight[weight_index];
        }
        if (dw != 0) {
          dw[weight_index] += dacc * (float)((int)x[x_index] - input_zp);
        }
      }
    }
  }
}
