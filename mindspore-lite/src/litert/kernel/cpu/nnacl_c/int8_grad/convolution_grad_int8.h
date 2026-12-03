/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef NNACL_C_INT8_GRAD_CONVOLUTION_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_CONVOLUTION_GRAD_INT8_H_
#include <stdint.h>

#include "nnacl_c/conv_parameter.h"
#ifdef __cplusplus
extern "C" {
#endif
void Conv2DGradInt8(const float *dy, const int8_t *input, const int8_t *weight_ohwi, const int8_t *output,
                    const ConvParameter *param, const float *effective_scale, int input_zero_point,
                    int output_zero_point, int apply_relu, float *dx, float *dw, float *db);
void PackConvWeightOhwiToOihwInt8(const int8_t *source, int8_t *destination, int output_channel, int kernel_h,
                                  int kernel_w, int input_channel);
#ifdef __cplusplus
}
#endif
#endif
