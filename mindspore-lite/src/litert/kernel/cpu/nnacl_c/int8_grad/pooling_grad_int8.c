/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/pooling_grad_int8.h"

#include <limits.h>

void MaxPoolGradInt8(const float *dy, const int8_t *input, const PoolingParameter *param,
                     const PoolingComputeParam *compute, float input_output_scale_ratio, float *dx) {
  const int input_plane = compute->input_h_ * compute->input_w_ * compute->input_channel_;
  const int output_plane = compute->output_h_ * compute->output_w_ * compute->output_channel_;
  for (int i = 0; i < compute->input_batch_ * input_plane; ++i) {
    dx[i] = 0.0f;
  }
  for (int batch = 0; batch < compute->input_batch_; ++batch) {
    for (int oh = 0; oh < compute->output_h_; ++oh) {
      for (int ow = 0; ow < compute->output_w_; ++ow) {
        for (int channel = 0; channel < compute->input_channel_; ++channel) {
          const int base_h = oh * param->stride_h_ - param->pad_u_;
          const int base_w = ow * param->stride_w_ - param->pad_l_;
          int max_index = -1;
          int8_t max_value = INT8_MIN;
          for (int kh = 0; kh < compute->window_h_; ++kh) {
            const int ih = base_h + kh;
            if (ih < 0 || ih >= compute->input_h_) {
              continue;
            }
            for (int kw = 0; kw < compute->window_w_; ++kw) {
              const int iw = base_w + kw;
              if (iw < 0 || iw >= compute->input_w_) {
                continue;
              }
              const int index = batch * input_plane + (ih * compute->input_w_ + iw) * compute->input_channel_ + channel;
              if (max_index < 0 || input[index] > max_value) {
                max_value = input[index];
                max_index = index;
              }
            }
          }
          if (max_index >= 0) {
            const int output_index =
              batch * output_plane + (oh * compute->output_w_ + ow) * compute->output_channel_ + channel;
            dx[max_index] += dy[output_index] * input_output_scale_ratio;
          }
        }
      }
    }
  }
}
