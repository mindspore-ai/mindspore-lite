/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8/instance_norm_int8.h"

#include <math.h>
#include <limits.h>
#include "nnacl_c/common_func.h"

static int InstanceNormOffsetInt8(int batch_index, int channel_index, int inner_index, int channel, int inner_size,
                                  int nhwc) {
  if (nhwc != 0) {
    return (batch_index * inner_size + inner_index) * channel + channel_index;
  }
  return (batch_index * channel + channel_index) * inner_size + inner_index;
}

static int ValidNormParams(int batch, int channel, int inner_size, float epsilon) {
  return batch > 0 && channel > 0 && inner_size > 0 && isfinite(epsilon) && epsilon > 0.0f &&
         batch <= INT_MAX / channel / inner_size;
}

static int ValidNormScales(float x, float gamma, float beta, float output) {
  return isfinite(x) && isfinite(gamma) && isfinite(beta) && isfinite(output) && x > 0.0f && gamma > 0.0f &&
         beta > 0.0f && output > 0.0f;
}

void InstanceNormInt8(const int8_t *input, const int8_t *gamma, const int8_t *beta, int8_t *output, int batch,
                      int channel, int inner_size, float epsilon, int nhwc, float input_scale, int input_zero_point,
                      float gamma_scale, int gamma_zero_point, float beta_scale, int beta_zero_point,
                      float output_scale, int output_zero_point) {
  if (input == NULL || gamma == NULL || beta == NULL || output == NULL ||
      !ValidNormParams(batch, channel, inner_size, epsilon) ||
      !ValidNormScales(input_scale, gamma_scale, beta_scale, output_scale)) {
    return;
  }
  for (int b = 0; b < batch; ++b) {
    for (int c = 0; c < channel; ++c) {
      double sum_x = 0.0;
      double sum_square = 0.0;
      for (int inner = 0; inner < inner_size; ++inner) {
        const int index = InstanceNormOffsetInt8(b, c, inner, channel, inner_size, nhwc);
        const double value = ((int)input[index] - input_zero_point) * (double)input_scale;
        sum_x += value;
        sum_square += value * value;
      }
      const double mean = sum_x / (double)inner_size;
      double variance = sum_square / (double)inner_size - mean * mean;
      if (variance < 0.0) {
        variance = 0.0;
      }
      const double denominator = variance + (double)epsilon;
      const double inverse_std = denominator > 0.0 ? 1.0 / sqrt(denominator) : 0.0;
      const double real_gamma = ((int)gamma[c] - gamma_zero_point) * (double)gamma_scale;
      const double real_beta = ((int)beta[c] - beta_zero_point) * (double)beta_scale;
      for (int inner = 0; inner < inner_size; ++inner) {
        const int index = InstanceNormOffsetInt8(b, c, inner, channel, inner_size, nhwc);
        const double value = ((int)input[index] - input_zero_point) * (double)input_scale;
        const double normalized = (value - mean) * inverse_std;
        const float quantized = (float)((normalized * real_gamma + real_beta) / output_scale + output_zero_point);
        output[index] = NNACLRoundClampInt8(quantized);
      }
    }
  }
}
