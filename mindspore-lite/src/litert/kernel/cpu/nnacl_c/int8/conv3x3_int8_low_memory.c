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

#include <stdbool.h>

#include "nnacl_c/int8/conv3x3_int8_low_memory.h"

#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

enum { kConv3x3Int8Plane = 3 * 3 };

// Tap k = kh * 3 + kw of the window around the input element x_c; the filter stays [oc][kh][kw][ic].
// The body accumulates f * x and removes input_zp * sum(f) once per output (zp_comp). A border region covers
// part of the taps only, so it subtracts the input zero point element by element.
#define CONV3X3_INT8_ACC_TAP(c_in, row, k)                                      \
  do {                                                                          \
    const int8_t *f_tap = oc->filter + (k) * (c_in);                            \
    const int8_t *x_tap = x_c + ((k) / 3 - 1) * (row) + ((k) % 3 - 1) * (c_in); \
    for (int c = 0; c < (c_in); c++) {                                          \
      sum += f_tap[c] * (int32_t)x_tap[c];                                      \
    }                                                                           \
  } while (0)
#define CONV3X3_INT8_ACC_TAP_ZP(c_in, row, k)                                   \
  do {                                                                          \
    const int8_t *f_tap = oc->filter + (k) * (c_in);                            \
    const int8_t *x_tap = x_c + ((k) / 3 - 1) * (row) + ((k) % 3 - 1) * (c_in); \
    for (int c = 0; c < (c_in); c++) {                                          \
      sum += f_tap[c] * ((int32_t)x_tap[c] - ctx->input_zp);                    \
    }                                                                           \
  } while (0)
#define CONV3X3_INT8_SKIP_TAP(c_in, row, k) \
  do {                                      \
  } while (0)

#define CONV3X3_INT8_WINDOW(c_in, row, a0, a1, a2, a3, a4, a5, a6, a7, a8) \
  a0(c_in, row, 0);                                                        \
  a1(c_in, row, 1);                                                        \
  a2(c_in, row, 2);                                                        \
  a3(c_in, row, 3);                                                        \
  a4(c_in, row, 4);                                                        \
  a5(c_in, row, 5);                                                        \
  a6(c_in, row, 6);                                                        \
  a7(c_in, row, 7);                                                        \
  a8(c_in, row, 8);

// Expands the tap list before CONV3X3_INT8_WINDOW counts its arguments.
#define CONV3X3_INT8_TAP_WINDOW(c_in, row, taps) CONV3X3_INT8_WINDOW(c_in, row, taps)

// One rectangle [h0, h1) x [w0, w1) of the output plane, whose windows all share the tap set taps.
#define CONV3X3_INT8_DEFINE_REGION(name, c_in, c_out, h, w, h0, h1, w0, w1, acc, taps, zp_comp)                  \
  static void Conv3x3Int8##name(const ConvInt8LowMemCtx *ctx, const ConvInt8LowMemOc *oc, const int8_t *x_plane, \
                                int8_t *out_plane) {                                                             \
    for (int oh = (h0); oh < (h1); oh++) {                                                                       \
      for (int ow = (w0); ow < (w1); ow++) {                                                                     \
        const int8_t *x_c = x_plane + ((oh) * (w) + (ow)) * (c_in);                                              \
        int32_t sum = 0;                                                                                         \
        CONV3X3_INT8_TAP_WINDOW(c_in, (c_in) * (w), taps(acc, CONV3X3_INT8_SKIP_TAP))                            \
        out_plane[((oh) * (w) + (ow)) * (c_out) + oc->oc] =                                                      \
          ConvInt8LowMemRequant(ctx, oc, sum - (zp_comp) + oc->bias);                                            \
      }                                                                                                          \
    }                                                                                                            \
  }

// Locked kernel for one [1, h, w, c_in] plane convolved with [c_out][3][3][c_in]: pad 1, stride 1, dilation 1.
#define CONV3X3_INT8_DEFINE_LOCKED(name, c_in, c_out, h, w)                                                      \
  CONV3X3_INT8_DEFINE_REGION(name##Body, c_in, c_out, h, w, 1, (h) - 1, 1, (w) - 1, CONV3X3_INT8_ACC_TAP,        \
                             CONV3X3_INT8_ALL_TAPS, oc->zp_comp)                                                 \
  CONV3X3_INT8_DEFINE_REGION(name##Top, c_in, c_out, h, w, 0, 1, 1, (w) - 1, CONV3X3_INT8_ACC_TAP_ZP,            \
                             CONV3X3_INT8_TOP_TAPS, 0)                                                           \
  CONV3X3_INT8_DEFINE_REGION(name##Bottom, c_in, c_out, h, w, (h) - 1, (h), 1, (w) - 1, CONV3X3_INT8_ACC_TAP_ZP, \
                             CONV3X3_INT8_BOTTOM_TAPS, 0)                                                        \
  CONV3X3_INT8_DEFINE_REGION(name##Left, c_in, c_out, h, w, 1, (h) - 1, 0, 1, CONV3X3_INT8_ACC_TAP_ZP,           \
                             CONV3X3_INT8_LEFT_TAPS, 0)                                                          \
  CONV3X3_INT8_DEFINE_REGION(name##Right, c_in, c_out, h, w, 1, (h) - 1, (w) - 1, (w), CONV3X3_INT8_ACC_TAP_ZP,  \
                             CONV3X3_INT8_RIGHT_TAPS, 0)                                                         \
  CONV3X3_INT8_DEFINE_REGION(name##TopLeft, c_in, c_out, h, w, 0, 1, 0, 1, CONV3X3_INT8_ACC_TAP_ZP,              \
                             CONV3X3_INT8_TOP_LEFT_TAPS, 0)                                                      \
  CONV3X3_INT8_DEFINE_REGION(name##TopRight, c_in, c_out, h, w, 0, 1, (w) - 1, (w), CONV3X3_INT8_ACC_TAP_ZP,     \
                             CONV3X3_INT8_TOP_RIGHT_TAPS, 0)                                                     \
  CONV3X3_INT8_DEFINE_REGION(name##BottomLeft, c_in, c_out, h, w, (h) - 1, (h), 0, 1, CONV3X3_INT8_ACC_TAP_ZP,   \
                             CONV3X3_INT8_BOTTOM_LEFT_TAPS, 0)                                                   \
  CONV3X3_INT8_DEFINE_REGION(name##BottomRight, c_in, c_out, h, w, (h) - 1, (h), (w) - 1, (w),                   \
                             CONV3X3_INT8_ACC_TAP_ZP, CONV3X3_INT8_BOTTOM_RIGHT_TAPS, 0)                         \
  static void Conv3x3Int8##name(const ConvInt8LowMemCtx *ctx) {                                                  \
    for (int oc = 0; oc < (c_out); oc++) {                                                                       \
      ConvInt8LowMemOc cur = {0};                                                                                \
      ConvInt8LowMemInitOc(ctx, &cur, oc, kConv3x3Int8Plane *(c_in));                                            \
      Conv3x3Int8##name##Body(ctx, &cur, ctx->input, ctx->output);                                               \
      Conv3x3Int8##name##Top(ctx, &cur, ctx->input, ctx->output);                                                \
      Conv3x3Int8##name##Bottom(ctx, &cur, ctx->input, ctx->output);                                             \
      Conv3x3Int8##name##Left(ctx, &cur, ctx->input, ctx->output);                                               \
      Conv3x3Int8##name##Right(ctx, &cur, ctx->input, ctx->output);                                              \
      Conv3x3Int8##name##TopLeft(ctx, &cur, ctx->input, ctx->output);                                            \
      Conv3x3Int8##name##TopRight(ctx, &cur, ctx->input, ctx->output);                                           \
      Conv3x3Int8##name##BottomLeft(ctx, &cur, ctx->input, ctx->output);                                         \
      Conv3x3Int8##name##BottomRight(ctx, &cur, ctx->input, ctx->output);                                        \
    }                                                                                                            \
  }

// A is a tap reading the plane, S a tap on the zero padding; the layouts follow the regions they name.
//   all     top     bottom  left    right   top-    top-     bottom- bottom-
//                                                   left    right    left    right
//   A A A   S S S   A A A   S A A   A A S   S S S   S S S    S A A   A A S
//   A A A   A A A   A A A   S A A   A A S   S A A   A A S    S A A   A A S
//   A A A   A A A   S S S   S A A   A A S   S A A   A A S    S S S   S S S
#define CONV3X3_INT8_ALL_TAPS(acc, skip) acc, acc, acc, acc, acc, acc, acc, acc, acc
#define CONV3X3_INT8_TOP_TAPS(acc, skip) skip, skip, skip, acc, acc, acc, acc, acc, acc
#define CONV3X3_INT8_BOTTOM_TAPS(acc, skip) acc, acc, acc, acc, acc, acc, skip, skip, skip
#define CONV3X3_INT8_LEFT_TAPS(acc, skip) skip, acc, acc, skip, acc, acc, skip, acc, acc
#define CONV3X3_INT8_RIGHT_TAPS(acc, skip) acc, acc, skip, acc, acc, skip, acc, acc, skip
#define CONV3X3_INT8_TOP_LEFT_TAPS(acc, skip) skip, skip, skip, skip, acc, acc, skip, acc, acc
#define CONV3X3_INT8_TOP_RIGHT_TAPS(acc, skip) skip, skip, skip, acc, acc, skip, acc, acc, skip
#define CONV3X3_INT8_BOTTOM_LEFT_TAPS(acc, skip) skip, acc, acc, skip, acc, acc, skip, skip, skip
#define CONV3X3_INT8_BOTTOM_RIGHT_TAPS(acc, skip) acc, acc, skip, acc, acc, skip, skip, skip, skip

// Geometries of the LeNet-5 convolutions the HiSpark.AI reference application runs. Each convolution takes the
// channels of the one before it, and their planes are fixed, so the kernels generated for them below bake the
// geometry in and unroll the channel loops.
enum {
  kLeNetConv1InChannel = 1,
  kLeNetConv1OutChannel = 16,
  kLeNetConv1PlaneHeight = 25,
  kLeNetConv1PlaneWidth = 24,
  kLeNetConv2InChannel = kLeNetConv1OutChannel,
  kLeNetConv2OutChannel = 32,
  kLeNetConv2PlaneHeight = 12,
  kLeNetConv2PlaneWidth = 12,
  kLeNetConv3InChannel = kLeNetConv2OutChannel,
  kLeNetConv3OutChannel = 64,
  kLeNetConv3PlaneHeight = 6,
  kLeNetConv3PlaneWidth = 6,
};

// name, input channels, output channels, plane height, plane width; one line per compile-time kernel.
#define CONV3X3_INT8_LOCKED_KERNELS(X)                                                                      \
  X(LeNetConv1, kLeNetConv1InChannel, kLeNetConv1OutChannel, kLeNetConv1PlaneHeight, kLeNetConv1PlaneWidth) \
  X(LeNetConv2, kLeNetConv2InChannel, kLeNetConv2OutChannel, kLeNetConv2PlaneHeight, kLeNetConv2PlaneWidth) \
  X(LeNetConv3, kLeNetConv3InChannel, kLeNetConv3OutChannel, kLeNetConv3PlaneHeight, kLeNetConv3PlaneWidth)

CONV3X3_INT8_LOCKED_KERNELS(CONV3X3_INT8_DEFINE_LOCKED)

#undef CONV3X3_INT8_ACC_TAP
#undef CONV3X3_INT8_ACC_TAP_ZP
#undef CONV3X3_INT8_SKIP_TAP
#undef CONV3X3_INT8_WINDOW
#undef CONV3X3_INT8_TAP_WINDOW
#undef CONV3X3_INT8_DEFINE_REGION
#undef CONV3X3_INT8_DEFINE_LOCKED
#undef CONV3X3_INT8_ALL_TAPS
#undef CONV3X3_INT8_TOP_TAPS
#undef CONV3X3_INT8_BOTTOM_TAPS
#undef CONV3X3_INT8_LEFT_TAPS
#undef CONV3X3_INT8_RIGHT_TAPS
#undef CONV3X3_INT8_TOP_LEFT_TAPS
#undef CONV3X3_INT8_TOP_RIGHT_TAPS
#undef CONV3X3_INT8_BOTTOM_LEFT_TAPS
#undef CONV3X3_INT8_BOTTOM_RIGHT_TAPS

// The locked kernels fix the geometry at compile time and accumulate f * x without the input zero point, so they
// need one plane, symmetric one pixel padding and a filter zero point of 0 for every channel.
static bool Conv3x3Int8LockedGeometry(const ConvInt8LowMemCtx *ctx) {
  const ConvParameter *p = ctx->conv_param;
  if (ctx->batch != 1 || ctx->input_h != ctx->out_h || ctx->input_w != ctx->out_w || p->group_ != 1 ||
      p->kernel_h_ != 3 || p->kernel_w_ != 3 || p->stride_h_ != 1 || p->stride_w_ != 1 || p->dilation_h_ != 1 ||
      p->dilation_w_ != 1 || p->pad_u_ != 1 || p->pad_l_ != 1) {
    return false;
  }
  const size_t filter_num = (ctx->quant->per_channel_ & FILTER_PER_CHANNEL) ? ctx->quant->filter_arg_num_ : 1;
  for (size_t i = 0; i < filter_num; i++) {
    if (ctx->quant->filter_quant_args_[i].zp_ != 0) {
      return false;
    }
  }
  return true;
}

// A compile-time kernel together with the only geometry it is generated for.
typedef struct {
  int input_channel;
  int output_channel;
  int plane_height;
  int plane_width;
  void (*kernel)(const ConvInt8LowMemCtx *ctx);
} Conv3x3Int8LockedKernel;

#define CONV3X3_INT8_LOCKED_KERNEL_ENTRY(name, c_in, c_out, h, w) {c_in, c_out, h, w, Conv3x3Int8##name},
static const Conv3x3Int8LockedKernel kConv3x3Int8LockedKernels[] = {
  CONV3X3_INT8_LOCKED_KERNELS(CONV3X3_INT8_LOCKED_KERNEL_ENTRY)};
#undef CONV3X3_INT8_LOCKED_KERNEL_ENTRY
#undef CONV3X3_INT8_LOCKED_KERNELS

static const Conv3x3Int8LockedKernel *Conv3x3Int8FindLockedKernel(const ConvInt8LowMemCtx *ctx) {
  if (!Conv3x3Int8LockedGeometry(ctx)) {
    return NULL;
  }
  for (size_t i = 0; i < sizeof(kConv3x3Int8LockedKernels) / sizeof(kConv3x3Int8LockedKernels[0]); i++) {
    const Conv3x3Int8LockedKernel *kernel = &kConv3x3Int8LockedKernels[i];
    if (kernel->input_channel == ctx->input_channel && kernel->output_channel == ctx->oc_total &&
        kernel->plane_height == ctx->input_h && kernel->plane_width == ctx->input_w) {
      return kernel;
    }
  }
  return NULL;
}

void Conv3x3Int8LowMemory(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                          const int32_t *input_shape, const int32_t *output_shape, const ConvParameter *conv_param,
                          bool nearest_even) {
  ConvInt8LowMemCtx ctx = {0};
  ConvInt8LowMemInitCtx(&ctx, input, output, filter, bias, input_shape, output_shape, conv_param, nearest_even);
  const Conv3x3Int8LockedKernel *kernel = Conv3x3Int8FindLockedKernel(&ctx);
  if (kernel != NULL) {
    kernel->kernel(&ctx);
    return;
  }
  ConvInt8LowMemory(input, output, filter, bias, input_shape, output_shape, conv_param, nearest_even);
}

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif
