/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef NNACL_C_INT8_GRAD_ACTIVATION_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_ACTIVATION_GRAD_INT8_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void ReluGradInt8(const float *dy, const int8_t *input, float *dx, int elements, int input_zero_point,
                  float input_output_scale_ratio);
void LReluGradInt8(const float *dy, const int8_t *input, float *dx, int elements, int input_zero_point,
                   float input_output_scale_ratio, float alpha);
void ReluMaskGradInt8(const float *dy, const int8_t *output, float *masked_dy, int elements, int output_zero_point);
#ifdef __cplusplus
}
#endif
#endif
