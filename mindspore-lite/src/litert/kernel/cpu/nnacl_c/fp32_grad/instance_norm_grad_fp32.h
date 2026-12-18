/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_INSTANCE_NORM_GRAD_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_INSTANCE_NORM_GRAD_FP32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void InstanceNormGradFp32(const float *x, const float *dy, const float *gamma, float *dx, float *dgamma, float *dbeta,
                          int batch, int channel, int inner_size, float epsilon, int nhwc);

void InstanceNormGradInt8(const int8_t *x, const float *dy, const int8_t *gamma, float *dx, float *dgamma, float *dbeta,
                          int batch, int channel, int inner_size, float epsilon, int nhwc, float x_scale,
                          int x_zero_point, float gamma_scale, int gamma_zero_point, float beta_scale,
                          float output_scale);

#ifdef __cplusplus
}
#endif
#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_INSTANCE_NORM_GRAD_FP32_H
