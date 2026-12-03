/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef NNACL_C_INT8_GRAD_SGD_INT8_H_
#define NNACL_C_INT8_GRAD_SGD_INT8_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void SgdMomentumUpdateInt8(int8_t *weight, float *momentum, const float *grad, const float *inv_scale_square,
                           int output_size, int inner_size, float learning_rate, float momentum_value);
void SgdMomentumUpdateInt32(int32_t *weight, float *momentum, const float *grad, const float *inv_scale_square,
                            int output_size, int inner_size, float learning_rate, float momentum_value);
#ifdef __cplusplus
}
#endif
#endif
