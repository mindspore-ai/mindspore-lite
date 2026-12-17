/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/activation_grad_int8.h"

void ReluGradInt8(const float *dy, const int8_t *input, float *dx, int elements, int input_zero_point,
                  float input_output_scale_ratio) {
  for (int i = 0; i < elements; ++i) {
    dx[i] = input[i] <= input_zero_point ? 0.0f : dy[i] * input_output_scale_ratio;
  }
}

void LReluGradInt8(const float *dy, const int8_t *input, float *dx, int elements, int input_zero_point,
                   float input_output_scale_ratio, float alpha) {
  for (int i = 0; i < elements; ++i) {
    dx[i] = input[i] > input_zero_point ? dy[i] * input_output_scale_ratio : dy[i] * input_output_scale_ratio * alpha;
  }
}

void ReluMaskGradInt8(const float *dy, const int8_t *output, float *masked_dy, int elements, int output_zero_point) {
  for (int i = 0; i < elements; ++i) {
    masked_dy[i] = output[i] <= output_zero_point ? 0.0f : dy[i];
  }
}
