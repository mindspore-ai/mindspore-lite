/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stddef.h>

#include "nnacl_c/int8/conv_int8_low_memory.h"

#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

// full-window outputs: every tap lies inside the input, the input zero point is compensated once per channel
static void ConvInt8LowMemBody(const ConvInt8LowMemCtx *ctx, const ConvInt8LowMemOc *oc, const int8_t *input,
                               int8_t *output) {
  const ConvParameter *p = ctx->conv_param;
  const int ic = ctx->input_channel;
  const int row = ctx->input_w * ic;
  const int oc_total = ctx->oc_total;
  for (int h = ctx->body_h0; h < ctx->body_h1; h++) {
    const int8_t *x_h = input + (h * p->stride_h_ - p->pad_u_) * row;
    int8_t *out_h = output + h * ctx->out_w * oc_total + oc->oc;
    for (int w = ctx->body_w0; w < ctx->body_w1; w++) {
      const int8_t *x_w = x_h + (w * p->stride_w_ - p->pad_l_) * ic;
      const int8_t *f_tap = oc->filter;
      int32_t acc = 0;
      for (int kh = 0; kh < p->kernel_h_; kh++) {
        const int8_t *x_tap = x_w + kh * p->dilation_h_ * row;
        for (int kw = 0; kw < p->kernel_w_; kw++) {
          const int8_t *x_ic = x_tap + kw * p->dilation_w_ * ic;
          for (int c = 0; c < ic; c++) {
            acc += f_tap[c] * (int32_t)x_ic[c];
          }
          f_tap += ic;
        }
      }
      out_h[w * oc_total] = ConvInt8LowMemRequant(ctx, oc, acc - oc->zp_comp + oc->bias);
    }
  }
}

// outputs outside the body; while skip_body is clear the per-tap path covers the body as well (filter zero point)
static void ConvInt8LowMemBorder(const ConvInt8LowMemCtx *ctx, const ConvInt8LowMemOc *oc, const int8_t *input,
                                 int8_t *output, bool skip_body) {
  const ConvParameter *p = ctx->conv_param;
  const int ic = ctx->input_channel;
  const int row = ctx->input_w * ic;
  const int oc_total = ctx->oc_total;
  for (int h = 0; h < ctx->out_h; h++) {
    const bool body_row = skip_body && h >= ctx->body_h0 && h < ctx->body_h1;
    int w = 0;
    while (w < ctx->out_w) {
      if (body_row && w == ctx->body_w0 && ctx->body_w1 > ctx->body_w0) {
        w = ctx->body_w1;
        continue;
      }
      int32_t acc = 0;
      for (int kh = 0; kh < p->kernel_h_; kh++) {
        const int h_in = h * p->stride_h_ - p->pad_u_ + kh * p->dilation_h_;
        if (h_in < 0 || h_in >= ctx->input_h) {
          continue;
        }
        const int8_t *x_row = input + h_in * row;
        const int8_t *f_row = oc->filter + kh * p->kernel_w_ * ic;
        for (int kw = 0; kw < p->kernel_w_; kw++) {
          const int w_in = w * p->stride_w_ - p->pad_l_ + kw * p->dilation_w_;
          if (w_in < 0 || w_in >= ctx->input_w) {
            continue;
          }
          const int8_t *x_tap = x_row + w_in * ic;
          const int8_t *f_tap = f_row + kw * ic;
          for (int c = 0; c < ic; c++) {
            acc += (f_tap[c] - oc->filter_zp) * ((int32_t)x_tap[c] - ctx->input_zp);
          }
        }
      }
      output[(h * ctx->out_w + w) * oc_total + oc->oc] = ConvInt8LowMemRequant(ctx, oc, acc + oc->bias);
      w++;
    }
  }
}

void ConvInt8LowMemory(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                       const int32_t *input_shape, const int32_t *output_shape, const ConvParameter *conv_param,
                       bool nearest_even) {
  ConvInt8LowMemCtx ctx = {0};
  ConvInt8LowMemInitCtx(&ctx, input, output, filter, bias, input_shape, output_shape, conv_param, nearest_even);
  const int filter_stride = conv_param->kernel_h_ * conv_param->kernel_w_ * ctx.input_channel;
  const size_t input_plane = (size_t)ctx.input_h * ctx.input_w * ctx.input_channel;
  const size_t output_plane = (size_t)ctx.out_h * ctx.out_w * ctx.oc_total;
  for (int oc = 0; oc < ctx.oc_total; oc++) {
    ConvInt8LowMemOc cur = {0};
    ConvInt8LowMemInitOc(&ctx, &cur, oc, filter_stride);
    const bool centered = cur.filter_zp == 0;
    for (int n = 0; n < ctx.batch; n++) {
      const int8_t *in_plane = input + n * input_plane;
      int8_t *out_plane = output + n * output_plane;
      if (centered) {
        ConvInt8LowMemBody(&ctx, &cur, in_plane, out_plane);
      }
      ConvInt8LowMemBorder(&ctx, &cur, in_plane, out_plane, centered);
    }
  }
}

// one NHWC plane [1, w, c]: only the width axis is convolved, so the bounds test sits in the kw loop
static void Conv1DInt8LowMemPlane(const ConvInt8LowMemCtx *ctx) {
  const ConvParameter *p = ctx->conv_param;
  const int ic = ctx->input_channel;
  const int oc_total = ctx->oc_total;
  const int filter_stride = p->kernel_w_ * ic;
  for (int oc = 0; oc < oc_total; oc++) {
    ConvInt8LowMemOc cur = {0};
    ConvInt8LowMemInitOc(ctx, &cur, oc, filter_stride);
    int8_t *out_oc = ctx->output + oc;
    for (int w = 0; w < ctx->out_w; w++, out_oc += oc_total) {
      const int w_base = w * p->stride_w_ - p->pad_l_;
      const int8_t *f_kw = cur.filter;
      int32_t acc = 0;
      for (int kw = 0; kw < p->kernel_w_; kw++, f_kw += ic) {
        const int w_in = w_base + kw * p->dilation_w_;
        if (w_in < 0 || w_in >= ctx->input_w) {
          continue;
        }
        const int8_t *x_tap = ctx->input + w_in * ic;
        for (int c = 0; c < ic; c++) {
          acc += (f_kw[c] - cur.filter_zp) * ((int32_t)x_tap[c] - ctx->input_zp);
        }
      }
      *out_oc = ConvInt8LowMemRequant(ctx, &cur, acc + cur.bias);
    }
  }
}

void Conv1DInt8LowMemory(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                         const int32_t *input_shape, const int32_t *output_shape, const ConvParameter *conv_param,
                         bool nearest_even) {
  ConvInt8LowMemCtx ctx = {0};
  ConvInt8LowMemInitCtx(&ctx, input, output, filter, bias, input_shape, output_shape, conv_param, nearest_even);
  const size_t input_plane = (size_t)ctx.input_h * ctx.input_w * ctx.input_channel;
  const size_t output_plane = (size_t)ctx.out_h * ctx.out_w * ctx.oc_total;
  for (int n = 0; n < ctx.batch; n++) {
    ctx.input = input + n * input_plane;
    ctx.output = output + n * output_plane;
    Conv1DInt8LowMemPlane(&ctx);
  }
}

void Conv1DInt8LowMemorySingleBatch(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                                    const int32_t *input_shape, const int32_t *output_shape,
                                    const ConvParameter *conv_param, bool nearest_even) {
  ConvInt8LowMemCtx ctx = {0};
  ConvInt8LowMemInitCtx(&ctx, input, output, filter, bias, input_shape, output_shape, conv_param, nearest_even);
  Conv1DInt8LowMemPlane(&ctx);
}

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif
