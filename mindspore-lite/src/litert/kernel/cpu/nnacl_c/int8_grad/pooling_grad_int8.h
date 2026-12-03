/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef NNACL_C_INT8_GRAD_POOLING_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_POOLING_GRAD_INT8_H_
#include <stdint.h>

#include "nnacl_c/kernel/pooling.h"
#include "nnacl_c/pooling_parameter.h"
#ifdef __cplusplus
extern "C" {
#endif
void MaxPoolGradInt8(const float *dy, const int8_t *input, const PoolingParameter *param,
                     const PoolingComputeParam *compute, float input_output_scale_ratio, float *dx);
#ifdef __cplusplus
}
#endif
#endif
