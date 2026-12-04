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

#ifndef NNACL_INT8_CONV_INT8_LOW_MEMORY_H_
#define NNACL_INT8_CONV_INT8_LOW_MEMORY_H_

#include <stdbool.h>
#include <stddef.h>

#include "nnacl_c/conv_parameter.h"
#include "nnacl_c/int8/fixed_point.h"
#include "nnacl_c/int8/quantize.h"

#ifdef __cplusplus
extern "C" {
#endif

// Geometry and quantization shared by the int8 low-memory conv kernels.
typedef struct {
  const int8_t *input;  // every batch, NHWC
  int8_t *output;
  const int8_t *filter;
  const int32_t *bias;  // [oc], NULL when the conv has no bias
  const ConvParameter *conv_param;
  const ConvQuantArg *quant;
  int batch;
  int input_h;
  int input_w;
  int input_channel;  // an input row holds input_w * input_channel elements
  int out_h;
  int out_w;
  int oc_total;  // an output row holds out_w * oc_total elements
  int body_h0;   // body = outputs whose window lies entirely inside the input
  int body_h1;
  int body_w0;
  int body_w1;
  int input_zp;
  int output_zp;
  bool nearest_even;
} ConvInt8LowMemCtx;

// The output channel being computed.
typedef struct {
  const int8_t *filter;
  int oc;
  int quant_index;  // entry of the per-channel quantization arrays that applies to oc
  int filter_zp;
  int32_t bias;
  int32_t zp_comp;  // input_zp * sum(filter); only valid while filter_zp is 0
} ConvInt8LowMemOc;

static inline void ConvInt8LowMemInitCtx(ConvInt8LowMemCtx *ctx, const int8_t *input, int8_t *output,
                                         const int8_t *filter, const int32_t *bias, const int32_t *input_shape,
                                         const int32_t *output_shape, const ConvParameter *conv_param,
                                         bool nearest_even) {
  const ConvParameter *p = conv_param;
  ctx->input = input;
  ctx->output = output;
  ctx->filter = filter;
  ctx->bias = bias;
  ctx->conv_param = p;
  ctx->quant = &p->conv_quant_arg_;
  ctx->batch = input_shape[kNHWC_N];
  ctx->input_h = input_shape[kNHWC_H];
  ctx->input_w = input_shape[kNHWC_W];
  ctx->input_channel = input_shape[kNHWC_C];
  ctx->out_h = output_shape[kNHWC_H];
  ctx->out_w = output_shape[kNHWC_W];
  ctx->oc_total = output_shape[kNHWC_C];
  ctx->input_zp = ctx->quant->input_quant_args_[0].zp_;
  ctx->output_zp = ctx->quant->output_quant_args_[0].zp_;
  ctx->nearest_even = nearest_even;
  // a window is complete once h * stride - pad >= 0 and h * stride - pad + (kernel - 1) * dilation < input
  ctx->body_h0 = (p->pad_u_ + p->stride_h_ - 1) / p->stride_h_;
  int body_h1 = (ctx->input_h + p->pad_u_ - (p->kernel_h_ - 1) * p->dilation_h_ + p->stride_h_ - 1) / p->stride_h_;
  ctx->body_h1 = MSMIN(body_h1, ctx->out_h);
  ctx->body_w0 = (p->pad_l_ + p->stride_w_ - 1) / p->stride_w_;
  int body_w1 = (ctx->input_w + p->pad_l_ - (p->kernel_w_ - 1) * p->dilation_w_ + p->stride_w_ - 1) / p->stride_w_;
  ctx->body_w1 = MSMIN(body_w1, ctx->out_w);
}

static inline void ConvInt8LowMemInitOc(const ConvInt8LowMemCtx *ctx, ConvInt8LowMemOc *oc, int index,
                                        int filter_stride) {
  oc->oc = index;
  oc->filter = ctx->filter + (size_t)index * filter_stride;
  oc->quant_index = (ctx->quant->per_channel_ & FILTER_PER_CHANNEL) ? index : 0;
  oc->filter_zp = ctx->quant->filter_quant_args_[oc->quant_index].zp_;
  oc->bias = ctx->bias != NULL ? ctx->bias[index] : 0;
  oc->zp_comp = 0;
  if (oc->filter_zp == 0) {
    for (int t = 0; t < filter_stride; t++) {
      oc->zp_comp += oc->filter[t];
    }
    oc->zp_comp *= ctx->input_zp;
  }
}

// Scales acc down to int8 with the fixed-point multiplier of oc and clamps it to the fused activation range.
static inline int8_t ConvInt8LowMemRequant(const ConvInt8LowMemCtx *ctx, const ConvInt8LowMemOc *oc, int32_t acc) {
  const ConvQuantArg *quant = ctx->quant;
  const int i = oc->quant_index;
  if (ctx->nearest_even) {
    acc = MultiplyByQuantizedMultiplierToNearestEven(acc, quant->quant_multiplier_[i], quant->left_shift_[i],
                                                     quant->right_shift_[i]);
  } else {
    acc =
      MultiplyByQuantizedMultiplier(acc, quant->quant_multiplier_[i], quant->left_shift_[i], quant->right_shift_[i]);
  }
  acc += ctx->output_zp;
  return (int8_t)MSMIN(quant->out_act_max_[0], MSMAX(quant->out_act_min_[0], acc));
}

// NHWC int8 conv with the model filter [oc][kh][kw][ic]: no packed weights, no scratch buffer, no thread split.
// nearest_even requantizes with round-to-nearest-even, for models whose output quant declares roundType 3.
void ConvInt8LowMemory(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                       const int32_t *input_shape, const int32_t *output_shape, const ConvParameter *conv_param,
                       bool nearest_even);

// ConvInt8LowMemory for the 1D geometry (input_h == output_h == kernel_h == 1, pad_u_ == 0, stride_h_ == 1).
void Conv1DInt8LowMemory(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                         const int32_t *input_shape, const int32_t *output_shape, const ConvParameter *conv_param,
                         bool nearest_even);

// Conv1DInt8LowMemory with input_shape[0] == 1.
void Conv1DInt8LowMemorySingleBatch(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                                    const int32_t *input_shape, const int32_t *output_shape,
                                    const ConvParameter *conv_param, bool nearest_even);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_INT8_CONV_INT8_LOW_MEMORY_H_
