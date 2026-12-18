/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/convolution_grad_int8.h"

void PackConvWeightOhwiToOihwInt8(const int8_t *source, int8_t *destination, int output_channel, int kernel_h,
                                  int kernel_w, int input_channel) {
  for (int out = 0; out < output_channel; ++out) {
    for (int kh = 0; kh < kernel_h; ++kh) {
      for (int kw = 0; kw < kernel_w; ++kw) {
        for (int in = 0; in < input_channel; ++in) {
          const int source_index = ((out * kernel_h + kh) * kernel_w + kw) * input_channel + in;
          const int destination_index = ((out * input_channel + in) * kernel_h + kh) * kernel_w + kw;
          destination[destination_index] = source[source_index];
        }
      }
    }
  }
}

void Conv2DGradInt8(const float *dy, const int8_t *input, const int8_t *weight_ohwi, const int8_t *output,
                    const ConvParameter *param, const float *effective_scale, int input_zero_point,
                    int output_zero_point, int apply_relu, float *dx, float *dw, float *db) {
  const int input_elements = param->input_batch_ * param->input_h_ * param->input_w_ * param->input_channel_;
  const int weight_elements = param->output_channel_ * param->kernel_h_ * param->kernel_w_ * param->input_channel_;
  if (dx != 0) {
    for (int i = 0; i < input_elements; ++i) {
      dx[i] = 0.0f;
    }
  }
  if (dw != 0) {
    for (int i = 0; i < weight_elements; ++i) {
      dw[i] = 0.0f;
    }
  }
  if (db != 0) {
    for (int i = 0; i < param->output_channel_; ++i) {
      db[i] = 0.0f;
    }
  }
  for (int batch = 0; batch < param->input_batch_; ++batch) {
    for (int oh = 0; oh < param->output_h_; ++oh) {
      for (int ow = 0; ow < param->output_w_; ++ow) {
        for (int out = 0; out < param->output_channel_; ++out) {
          const int output_index =
            ((batch * param->output_h_ + oh) * param->output_w_ + ow) * param->output_channel_ + out;
          const float output_grad = apply_relu && output[output_index] <= output_zero_point ? 0.0f : dy[output_index];
          const float dacc = output_grad * effective_scale[out];
          if (db != 0) {
            db[out] += dacc;
          }
          for (int kh = 0; kh < param->kernel_h_; ++kh) {
            const int ih = oh * param->stride_h_ + kh * param->dilation_h_ - param->pad_u_;
            if (ih < 0 || ih >= param->input_h_) {
              continue;
            }
            for (int kw = 0; kw < param->kernel_w_; ++kw) {
              const int iw = ow * param->stride_w_ + kw * param->dilation_w_ - param->pad_l_;
              if (iw < 0 || iw >= param->input_w_) {
                continue;
              }
              for (int in = 0; in < param->input_channel_; ++in) {
                const int input_index =
                  ((batch * param->input_h_ + ih) * param->input_w_ + iw) * param->input_channel_ + in;
                const int weight_index =
                  ((out * param->kernel_h_ + kh) * param->kernel_w_ + kw) * param->input_channel_ + in;
                if (dw != 0) {
                  dw[weight_index] += dacc * (float)((int)input[input_index] - input_zero_point);
                }
                if (dx != 0) {
                  dx[input_index] += dacc * (float)weight_ohwi[weight_index];
                }
              }
            }
          }
        }
      }
    }
  }
}
