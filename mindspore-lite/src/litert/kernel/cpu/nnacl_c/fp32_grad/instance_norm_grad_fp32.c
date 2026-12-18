/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/fp32_grad/instance_norm_grad_fp32.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int InstanceNormOffset(int batch_index, int channel_index, int inner_index, int batch, int channel,
                              int inner_size, int nhwc) {
  (void)batch;
  if (nhwc != 0) {
    return (batch_index * inner_size + inner_index) * channel + channel_index;
  }
  return (batch_index * channel + channel_index) * inner_size + inner_index;
}

#include <limits.h>
static int ValidInstanceNormShape(int batch, int channel, int inner_size, float epsilon) {
  return batch > 0 && channel > 0 && inner_size > 0 && isfinite(epsilon) && epsilon > 0 && batch <= INT_MAX / channel &&
         batch * channel <= INT_MAX / inner_size;
}

void InstanceNormGradFp32(const float *x, const float *dy, const float *gamma, float *dx, float *dgamma, float *dbeta,
                          int batch, int channel, int inner_size, float epsilon, int nhwc) {
  if (x == NULL || dy == NULL || gamma == NULL || !ValidInstanceNormShape(batch, channel, inner_size, epsilon)) {
    return;
  }
  if (dgamma != NULL) {
    memset(dgamma, 0, (size_t)channel * sizeof(float));
  }
  if (dbeta != NULL) {
    memset(dbeta, 0, (size_t)channel * sizeof(float));
  }
  for (int b = 0; b < batch; ++b) {
    for (int c = 0; c < channel; ++c) {
      double sum_x = 0.0;
      double sum_square = 0.0;
      for (int inner = 0; inner < inner_size; ++inner) {
        const int index = InstanceNormOffset(b, c, inner, batch, channel, inner_size, nhwc);
        const double value = x[index];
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
      double sum_dy = 0.0;
      double sum_dy_xhat = 0.0;
      for (int inner = 0; inner < inner_size; ++inner) {
        const int index = InstanceNormOffset(b, c, inner, batch, channel, inner_size, nhwc);
        const double xhat = ((double)x[index] - mean) * inverse_std;
        sum_dy += dy[index];
        sum_dy_xhat += (double)dy[index] * xhat;
      }
      if (dgamma != NULL) {
        dgamma[c] += (float)sum_dy_xhat;
      }
      if (dbeta != NULL) {
        dbeta[c] += (float)sum_dy;
      }
      if (dx != NULL) {
        const double scale = (double)gamma[c] * inverse_std / (double)inner_size;
        for (int inner = 0; inner < inner_size; ++inner) {
          const int index = InstanceNormOffset(b, c, inner, batch, channel, inner_size, nhwc);
          const double xhat = ((double)x[index] - mean) * inverse_std;
          dx[index] = (float)(scale * ((double)inner_size * dy[index] - sum_dy - xhat * sum_dy_xhat));
        }
      }
    }
  }
}

static int ValidNormScale(float scale) { return isfinite(scale) && scale > 0.0f; }

static int ValidNormScales(float x, float gamma, float beta, float output) {
  return ValidNormScale(x) && ValidNormScale(gamma) && ValidNormScale(beta) && ValidNormScale(output);
}

void InstanceNormGradInt8(const int8_t *x, const float *dy, const int8_t *gamma, float *dx, float *dgamma, float *dbeta,
                          int batch, int channel, int inner_size, float epsilon, int nhwc, float x_scale,
                          int x_zero_point, float gamma_scale, int gamma_zero_point, float beta_scale,
                          float output_scale) {
  if (x == NULL || dy == NULL || gamma == NULL || !ValidInstanceNormShape(batch, channel, inner_size, epsilon) ||
      !ValidNormScales(x_scale, gamma_scale, beta_scale, output_scale)) {
    return;
  }
  if (dgamma != NULL) {
    memset(dgamma, 0, (size_t)channel * sizeof(float));
  }
  if (dbeta != NULL) {
    memset(dbeta, 0, (size_t)channel * sizeof(float));
  }
  for (int b = 0; b < batch; ++b) {
    for (int c = 0; c < channel; ++c) {
      double sum_x = 0.0;
      double sum_square = 0.0;
      for (int inner = 0; inner < inner_size; ++inner) {
        const int index = InstanceNormOffset(b, c, inner, batch, channel, inner_size, nhwc);
        const double value = ((int)x[index] - x_zero_point) * (double)x_scale;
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
      double sum_dy = 0.0;
      double sum_dy_xhat = 0.0;
      for (int inner = 0; inner < inner_size; ++inner) {
        const int index = InstanceNormOffset(b, c, inner, batch, channel, inner_size, nhwc);
        const double value = ((int)x[index] - x_zero_point) * (double)x_scale;
        const double xhat = (value - mean) * inverse_std;
        const double output_gradient = (double)dy[index] / output_scale;
        sum_dy += output_gradient;
        sum_dy_xhat += output_gradient * xhat;
      }
      if (dgamma != NULL) {
        dgamma[c] += (float)(sum_dy_xhat * gamma_scale);
      }
      if (dbeta != NULL) {
        dbeta[c] += (float)(sum_dy * beta_scale);
      }
      if (dx != NULL) {
        const double real_gamma = ((int)gamma[c] - gamma_zero_point) * (double)gamma_scale;
        const double scale = real_gamma * inverse_std / (double)inner_size;
        for (int inner = 0; inner < inner_size; ++inner) {
          const int index = InstanceNormOffset(b, c, inner, batch, channel, inner_size, nhwc);
          const double value = ((int)x[index] - x_zero_point) * (double)x_scale;
          const double xhat = (value - mean) * inverse_std;
          const double output_gradient = (double)dy[index] / output_scale;
          dx[index] = (float)(scale * ((double)inner_size * output_gradient - sum_dy - xhat * sum_dy_xhat) * x_scale);
        }
      }
    }
  }
}
