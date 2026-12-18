/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef NNACL_C_INT8_GRAD_MATMUL_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_MATMUL_GRAD_INT8_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void MatMulGradInt8(const int8_t *x, const int8_t *weight, const float *dy, float *dx, float *dw, float *db,
                    const float *effective_scale, int input_zp, int batch, int input_size, int output_size,
                    int weight_transposed);
/* weight_zp has one entry per output channel. NULL retains symmetric-weight behavior.
 * dx, dw and db are independently optional, including frozen parameter gradients. */
void MatMulGradInt8Ex(const int8_t *x, const int8_t *weight, const float *dy, float *dx, float *dw, float *db,
                      const float *effective_scale, const int32_t *weight_zp, int input_zp, int batch, int input_size,
                      int output_size, int weight_transposed);
#ifdef __cplusplus
}
#endif
#endif
