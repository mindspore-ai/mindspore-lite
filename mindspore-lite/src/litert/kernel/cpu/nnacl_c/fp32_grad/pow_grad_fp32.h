/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_POW_GRAD_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_POW_GRAD_FP32_H
#ifdef __cplusplus
extern "C" {
#endif
int PowGradFp32(const float *dy, const float *x, const float *exponent, const float *y, float *dx, float *d_exponent,
                const int *x_shape, const int *exponent_shape, const int *output_shape, int rank, float scale,
                float shift);
int PowGradFp32Ex(const float *dy, const float *x, const float *exponent, const float *y, float *dx, float *d_exponent,
                  const int *x_shape, const int *exponent_shape, const int *output_shape, int rank, int exponent_const,
                  float scale, float shift);
#ifdef __cplusplus
}
#endif
#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_POW_GRAD_FP32_H
