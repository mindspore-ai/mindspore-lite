/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_INSTANCE_NORM_INT8_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_INSTANCE_NORM_INT8_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void InstanceNormInt8(const int8_t *input, const int8_t *gamma, const int8_t *beta, int8_t *output, int batch,
                      int channel, int inner_size, float epsilon, int nhwc, float input_scale, int input_zero_point,
                      float gamma_scale, int gamma_zero_point, float beta_scale, int beta_zero_point,
                      float output_scale, int output_zero_point);

#ifdef __cplusplus
}
#endif
#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_INSTANCE_NORM_INT8_H
