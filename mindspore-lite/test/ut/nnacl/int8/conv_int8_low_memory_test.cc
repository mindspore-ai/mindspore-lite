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
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nnacl_c/int8/conv3x3_int8_low_memory.h"
#include "nnacl_c/int8/conv_int8_low_memory.h"
#include "nnacl_c/int8/fixed_point.h"
#include "nnacl_c/int8/quantize.h"

namespace mindspore {

class ConvInt8LowMemoryTest : public ::testing::Test {
 public:
  ConvInt8LowMemoryTest() {}
};

namespace {

const unsigned int kRandomSeed = 7u;
const int kShapeSize = 4;
// Q31 fixed-point multiplier of one half.
const int32_t kOneHalf = 1 << 30;
// RoundingDivideByPOT clamps its exponent to this value.
const int kMaxDivideExponent = 31;
// Zero point of the asymmetric filters. In a per-channel asymmetric filter every kSymmetricPeriod-th output channel
// keeps a symmetric filter.
const int kAsymmetricZeroPoint = -36;
const int kSymmetricPeriod = 3;
// Filter values are drawn from [1 - kFilterHalfRange, kFilterHalfRange] and stay in int8 once the zero point is added.
const int kFilterHalfRange = 64;
const int kSquareKernelSize = 3;
const float kMinInputScale = 0.005f;
const float kMaxInputScale = 0.02f;
const float kMinOutputScale = 0.5f;
const float kMaxOutputScale = 2.0f;
const float kMinFilterScaleFactor = 0.5f;
const float kMaxFilterScaleFactor = 1.5f;
// Standard deviations of the uniform int8 input and of the filter without its zero point.
const float kInputStd = 255.0f / std::sqrt(12.0f);
const float kFilterStd = 127.0f / std::sqrt(12.0f);
// Standard deviation aimed at for the accumulators before the requantization, and range of the bias, in output quanta.
const float kAccumulatorStd = 32.0f;

// Geometry in NHWC. pad_h and pad_w are the total padding, pad_top and pad_left the part that precedes the input.
struct ConvGeometry {
  const char *name;
  int batch;
  int input_h;
  int input_w;
  int input_channel;
  int output_channel;
  int kernel_h;
  int kernel_w;
  int stride_h;
  int stride_w;
  int dilation_h;
  int dilation_w;
  int pad_h;
  int pad_w;
  int pad_top;
  int pad_left;
};

const ConvGeometry kConv2DGeometries[] = {
  {"1x1", 1, 5, 5, 4, 6, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0},
  {"3x3, same padding", 1, 7, 8, 3, 5, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
  {"3x3, stride 2, batch 2", 2, 9, 10, 2, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0},
  {"3x3, dilation 2", 1, 8, 7, 2, 3, 3, 3, 1, 1, 2, 2, 4, 4, 2, 2},
  {"3x3, padding at the bottom and right only", 1, 6, 5, 3, 4, 3, 3, 1, 1, 1, 1, 2, 2, 0, 0},
  {"3x3, padding wider than the kernel", 1, 4, 4, 2, 2, 3, 3, 1, 1, 1, 1, 6, 6, 3, 3},
  {"5x5, batch 3", 3, 6, 6, 2, 3, 5, 5, 1, 1, 1, 1, 4, 4, 2, 2},
  {"7x7, no complete window", 1, 5, 5, 2, 3, 7, 7, 1, 1, 1, 1, 6, 6, 3, 3},
  {"1x4, dilation 2, stride 2, batch 2", 2, 6, 9, 3, 3, 1, 4, 2, 1, 1, 2, 0, 1, 0, 1},
};

// Only the width is convolved: input_h and kernel_h are 1, and there is no vertical stride or padding.
const ConvGeometry kConv1DGeometries[] = {
  {"stride 2, left padding, batch 3", 3, 1, 10, 4, 6, 1, 3, 1, 2, 1, 1, 0, 1, 0, 1},
  {"padding at the right only", 1, 1, 7, 3, 5, 1, 3, 1, 1, 1, 1, 0, 2, 0, 0},
  {"dilation 3, kernel 2, batch 2", 2, 1, 9, 2, 3, 1, 2, 1, 1, 1, 3, 0, 4, 0, 2},
};

// The three LeNet convolutions, the shapes that have a compile-time 3x3 kernel.
const ConvGeometry kLeNetGeometries[] = {
  {"LeNet conv1", 1, 25, 24, 1, 16, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
  {"LeNet conv2", 1, 12, 12, 16, 32, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
  {"LeNet conv3", 1, 6, 6, 32, 64, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
};

// A 3x3 geometry without a compile-time kernel, it falls back to ConvInt8LowMemory.
const ConvGeometry kUnknownPlaneGeometry = {
  "8x8 plane, no compile-time kernel", 1, 8, 8, 3, 4, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1};

// The fused activation reaches the kernel through the clamp range only.
struct QuantStyle {
  const char *name;
  bool per_channel;
  bool asymmetric_filter;
  bool nearest_even;
  bool with_bias;
  ActType act_type;
};

const QuantStyle kQuantStyles[] = {
  {"per-tensor, symmetric", false, false, false, true, ActType_No},
  {"per-channel, symmetric, nearest-even", true, false, true, true, ActType_No},
  {"per-tensor, asymmetric, no bias, relu6", false, true, false, false, ActType_Relu6},
  {"per-channel, asymmetric, nearest-even, relu", true, true, true, true, ActType_Relu},
};

// One conv with its tensors and quantization parameters. It owns the memory that param points into, so it must not be
// copied or moved once InitQuantizedConv has run.
struct QuantizedConv {
  ConvGeometry geometry;
  int out_h;
  int out_w;
  int32_t input_shape[kShapeSize] = {};
  int32_t output_shape[kShapeSize] = {};
  bool nearest_even;
  int32_t act_min;
  int32_t act_max;
  std::vector<int8_t> input;
  std::vector<int8_t> filter;
  std::vector<int32_t> bias;
  std::vector<QuantArg> input_quant;
  std::vector<QuantArg> filter_quant;
  std::vector<QuantArg> output_quant;
  std::vector<double> real_multiplier;
  std::vector<int32_t> left_shift;
  std::vector<int32_t> right_shift;
  std::vector<int32_t> multiplier;
  ConvParameter param = {};
};

enum class KernelKind { kConv2D, kConv1D, kConv1DSingleBatch, kConv3x3 };

int TapNum(const ConvGeometry &geometry) { return geometry.kernel_h * geometry.kernel_w; }

int ConvOutputDim(int input, int pad, int kernel, int dilation, int stride) {
  return (input + pad - dilation * (kernel - 1) - 1) / stride + 1;
}

int OutputSize(const int32_t *output_shape) {
  int size = output_shape[kNHWC_N];
  for (int i = kNHWC_H; i < kShapeSize; i++) {
    size *= output_shape[i];
  }
  return size;
}

// The quantized multiplier is derived from the scales exactly as the coder derives it.
void SetQuantMultiplier(QuantizedConv *conv, int index) {
  conv->real_multiplier[index] =
    static_cast<double>(conv->input_quant[0].scale_) * conv->filter_quant[index].scale_ / conv->output_quant[0].scale_;
  QuantizeRoundParameterWithDoublePrecision(conv->real_multiplier[index], &conv->multiplier[index],
                                            &conv->left_shift[index], &conv->right_shift[index]);
}

// The clamp range the kernel applies in place of the fused activation, as the coder derives it.
void SetActivationRange(QuantizedConv *conv) {
  CalculateActivationRangeQuantized(conv->param.act_type_ == ActType_Relu, conv->param.act_type_ == ActType_Relu6,
                                    conv->output_quant[0].zp_, conv->output_quant[0].scale_, &conv->act_min,
                                    &conv->act_max);
}

void InitQuantizedConv(QuantizedConv *conv, const ConvGeometry &geometry, const QuantStyle &style) {
  *conv = QuantizedConv{};
  conv->geometry = geometry;
  conv->out_h =
    ConvOutputDim(geometry.input_h, geometry.pad_h, geometry.kernel_h, geometry.dilation_h, geometry.stride_h);
  conv->out_w =
    ConvOutputDim(geometry.input_w, geometry.pad_w, geometry.kernel_w, geometry.dilation_w, geometry.stride_w);
  ASSERT_GT(conv->out_h, 0);
  ASSERT_GT(conv->out_w, 0);
  const int quant_num = style.per_channel ? geometry.output_channel : 1;
  conv->input_shape[kNHWC_N] = geometry.batch;
  conv->input_shape[kNHWC_H] = geometry.input_h;
  conv->input_shape[kNHWC_W] = geometry.input_w;
  conv->input_shape[kNHWC_C] = geometry.input_channel;
  conv->output_shape[kNHWC_N] = geometry.batch;
  conv->output_shape[kNHWC_H] = conv->out_h;
  conv->output_shape[kNHWC_W] = conv->out_w;
  conv->output_shape[kNHWC_C] = geometry.output_channel;
  conv->nearest_even = style.nearest_even;
  conv->input.assign(geometry.batch * geometry.input_h * geometry.input_w * geometry.input_channel, 0);
  conv->filter.assign(geometry.output_channel * TapNum(geometry) * geometry.input_channel, 0);
  conv->bias.assign(style.with_bias ? geometry.output_channel : 0, 0);
  conv->input_quant.resize(1);
  conv->output_quant.resize(1);
  conv->filter_quant.resize(quant_num);
  conv->real_multiplier.resize(quant_num);
  conv->left_shift.resize(quant_num);
  conv->right_shift.resize(quant_num);
  conv->multiplier.resize(quant_num);

  ConvParameter *param = &conv->param;
  param->input_batch_ = geometry.batch;
  param->input_h_ = geometry.input_h;
  param->input_w_ = geometry.input_w;
  param->input_channel_ = geometry.input_channel;
  param->output_batch_ = geometry.batch;
  param->output_h_ = conv->out_h;
  param->output_w_ = conv->out_w;
  param->output_channel_ = geometry.output_channel;
  param->kernel_h_ = geometry.kernel_h;
  param->kernel_w_ = geometry.kernel_w;
  param->stride_h_ = geometry.stride_h;
  param->stride_w_ = geometry.stride_w;
  param->dilation_h_ = geometry.dilation_h;
  param->dilation_w_ = geometry.dilation_w;
  param->pad_u_ = geometry.pad_top;
  param->pad_d_ = geometry.pad_h - geometry.pad_top;
  param->pad_l_ = geometry.pad_left;
  param->pad_r_ = geometry.pad_w - geometry.pad_left;
  param->group_ = 1;
  param->act_type_ = style.act_type;
  auto *quant = &param->conv_quant_arg_;
  quant->input_quant_args_ = conv->input_quant.data();
  quant->filter_quant_args_ = conv->filter_quant.data();
  quant->output_quant_args_ = conv->output_quant.data();
  quant->real_multiplier_ = conv->real_multiplier.data();
  quant->left_shift_ = conv->left_shift.data();
  quant->right_shift_ = conv->right_shift.data();
  quant->quant_multiplier_ = conv->multiplier.data();
  quant->out_act_min_ = &conv->act_min;
  quant->out_act_max_ = &conv->act_max;
  quant->input_arg_num_ = 1;
  quant->filter_arg_num_ = quant_num;
  quant->output_arg_num_ = 1;
  quant->per_channel_ = style.per_channel ? FILTER_PER_CHANNEL : 0;
}

void BuildQuantizedConv(QuantizedConv *conv, const QuantStyle &style, std::mt19937 *rng) {
  const ConvGeometry &geometry = conv->geometry;
  const int quant_num = static_cast<int>(conv->filter_quant.size());
  std::uniform_int_distribution<> input_dist(INT8_MIN, INT8_MAX);
  std::uniform_int_distribution<> zero_point_dist(INT8_MIN, INT8_MAX);
  std::uniform_int_distribution<> filter_dist(1 - kFilterHalfRange, kFilterHalfRange);
  std::uniform_real_distribution<float> input_scale_dist(kMinInputScale, kMaxInputScale);
  std::uniform_real_distribution<float> output_scale_dist(kMinOutputScale, kMaxOutputScale);
  std::uniform_real_distribution<float> filter_scale_dist(kMinFilterScaleFactor, kMaxFilterScaleFactor);
  std::generate(conv->input.begin(), conv->input.end(), [&]() { return static_cast<int8_t>(input_dist(*rng)); });
  const float input_scale = input_scale_dist(*rng);
  const float output_scale = output_scale_dist(*rng);
  conv->input_quant[0] = {input_scale, zero_point_dist(*rng)};
  conv->output_quant[0] = {output_scale, zero_point_dist(*rng)};

  // The filter scales keep the accumulator within a few kAccumulatorStd of the output range, so that the requantization
  // is checked on values that are neither all clipped nor all close to zero.
  const float spread = kAccumulatorStd / (kInputStd * kFilterStd * std::sqrt(static_cast<float>(TapNum(geometry))));
  for (int i = 0; i < quant_num; i++) {
    const bool asymmetric = style.asymmetric_filter && !(style.per_channel && i % kSymmetricPeriod == 0);
    const float filter_scale = spread * filter_scale_dist(*rng) * output_scale / input_scale;
    conv->filter_quant[i] = {filter_scale, asymmetric ? kAsymmetricZeroPoint : 0};
    SetQuantMultiplier(conv, i);
  }
  const int filter_stride = TapNum(geometry) * geometry.input_channel;
  for (int oc = 0; oc < geometry.output_channel; oc++) {
    const int zero_point = conv->filter_quant[style.per_channel ? oc : 0].zp_;
    for (int t = 0; t < filter_stride; t++) {
      conv->filter[oc * filter_stride + t] = static_cast<int8_t>(filter_dist(*rng) + zero_point);
    }
  }
  if (style.with_bias) {
    std::uniform_real_distribution<float> bias_dist(-kAccumulatorStd, kAccumulatorStd);
    for (int oc = 0; oc < geometry.output_channel; oc++) {
      const double bias_scale =
        static_cast<double>(input_scale) * conv->filter_quant[style.per_channel ? oc : 0].scale_;
      conv->bias[oc] = static_cast<int32_t>(std::llround(bias_dist(*rng) * output_scale / bias_scale));
    }
  }
  SetActivationRange(conv);
}

// MultiplyByQuantizedMultiplier: round to nearest, ties toward positive infinity in the doubling high multiplication
// and ties away from zero in the power-of-two division. left_shift keeps the product inside int32, as it does in the
// kernel.
int32_t ReferenceRequant(int64_t acc, int32_t multiplier, int32_t left_shift, int32_t right_shift) {
  const int64_t product = acc * multiplier * (static_cast<int64_t>(1) << left_shift);
  const int64_t rounding = product >= 0 ? static_cast<int64_t>(1) << 30 : 1 - (static_cast<int64_t>(1) << 30);
  const int64_t high = (product + rounding) / (static_cast<int64_t>(1) << 31);
  const int exponent = std::min(-right_shift, kMaxDivideExponent);
  const int64_t divisor = static_cast<int64_t>(1) << exponent;
  const int64_t magnitude = (std::abs(high) + divisor / 2) / divisor;
  return static_cast<int32_t>(high >= 0 ? magnitude : -magnitude);
}

int64_t RoundHalfToEven(int64_t magnitude, int exponent) {
  const int64_t divisor = static_cast<int64_t>(1) << exponent;
  const int64_t quotient = magnitude / divisor;
  const int64_t twice_remainder = 2 * (magnitude % divisor);
  const bool round_up = twice_remainder > divisor || (twice_remainder == divisor && quotient % 2 != 0);
  return round_up ? quotient + 1 : quotient;
}

// MultiplyByQuantizedMultiplierToNearestEven on the magnitudes the sweeps below use: no saturation before the division
// by 2^exponent, which the clamp to int32 covers afterwards.
int32_t ReferenceNearestEven(int32_t value, int32_t multiplier, int32_t left_shift, int32_t right_shift) {
  const int exponent = kMaxDivideExponent - left_shift - right_shift;
  int64_t magnitude = std::abs(static_cast<int64_t>(value) * multiplier);
  if (exponent <= 0) {
    magnitude <<= -exponent;
  } else {
    magnitude = RoundHalfToEven(magnitude, exponent);
  }
  const int64_t result = static_cast<int64_t>(value) * multiplier < 0 ? -magnitude : magnitude;
  return static_cast<int32_t>(std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, result)));
}

// Direct NHWC convolution with int64 accumulators: a tap outside the input contributes nothing.
int8_t ReferenceOutput(const QuantizedConv &conv, int n, int oh, int ow, int oc) {
  const ConvGeometry &geometry = conv.geometry;
  const int quant_index = (conv.param.conv_quant_arg_.per_channel_ & FILTER_PER_CHANNEL) != 0 ? oc : 0;
  const int input_zp = conv.input_quant[0].zp_;
  const int filter_zp = conv.filter_quant[quant_index].zp_;
  int64_t acc = conv.bias.empty() ? 0 : conv.bias[oc];
  for (int kh = 0; kh < geometry.kernel_h; kh++) {
    const int h_in = oh * geometry.stride_h - geometry.pad_top + kh * geometry.dilation_h;
    if (h_in < 0 || h_in >= geometry.input_h) {
      continue;
    }
    for (int kw = 0; kw < geometry.kernel_w; kw++) {
      const int w_in = ow * geometry.stride_w - geometry.pad_left + kw * geometry.dilation_w;
      if (w_in < 0 || w_in >= geometry.input_w) {
        continue;
      }
      const int8_t *x =
        conv.input.data() + ((n * geometry.input_h + h_in) * geometry.input_w + w_in) * geometry.input_channel;
      const int8_t *f =
        conv.filter.data() + ((oc * geometry.kernel_h + kh) * geometry.kernel_w + kw) * geometry.input_channel;
      for (int c = 0; c < geometry.input_channel; c++) {
        acc += (static_cast<int>(x[c]) - input_zp) * (static_cast<int>(f[c]) - filter_zp);
      }
    }
  }
  const int quant = quant_index;
  const int32_t scaled =
    conv.nearest_even ? ReferenceNearestEven(static_cast<int32_t>(acc), conv.multiplier[quant], conv.left_shift[quant],
                                             conv.right_shift[quant])
                      : ReferenceRequant(acc, conv.multiplier[quant], conv.left_shift[quant], conv.right_shift[quant]);
  const int64_t value = static_cast<int64_t>(scaled) + conv.output_quant[0].zp_;
  return static_cast<int8_t>(std::max<int64_t>(conv.act_min, std::min<int64_t>(conv.act_max, value)));
}

void InvokeKernel(KernelKind kind, const QuantizedConv &conv, const int8_t *input, int8_t *output,
                  const int32_t *input_shape, const int32_t *output_shape) {
  const int8_t *filter = conv.filter.data();
  const int32_t *bias = conv.bias.empty() ? nullptr : conv.bias.data();
  const ConvParameter *param = &conv.param;
  switch (kind) {
    case KernelKind::kConv2D:
      ConvInt8LowMemory(input, output, filter, bias, input_shape, output_shape, param, conv.nearest_even);
      break;
    case KernelKind::kConv1D:
      Conv1DInt8LowMemory(input, output, filter, bias, input_shape, output_shape, param, conv.nearest_even);
      break;
    case KernelKind::kConv1DSingleBatch:
      Conv1DInt8LowMemorySingleBatch(input, output, filter, bias, input_shape, output_shape, param, conv.nearest_even);
      break;
    case KernelKind::kConv3x3:
      Conv3x3Int8LowMemory(input, output, filter, bias, input_shape, output_shape, param, conv.nearest_even);
      break;
  }
}

std::vector<int8_t> RunKernel(KernelKind kind, const QuantizedConv &conv) {
  std::vector<int8_t> output(OutputSize(conv.output_shape));
  InvokeKernel(kind, conv, conv.input.data(), output.data(), conv.input_shape, conv.output_shape);
  return output;
}

void CheckAgainstReference(const QuantizedConv &conv, const std::vector<int8_t> &output) {
  ASSERT_EQ(output.size(), static_cast<size_t>(OutputSize(conv.output_shape)));
  const ConvGeometry &geometry = conv.geometry;
  for (int n = 0; n < geometry.batch; n++) {
    for (int oh = 0; oh < conv.out_h; oh++) {
      for (int ow = 0; ow < conv.out_w; ow++) {
        for (int oc = 0; oc < geometry.output_channel; oc++) {
          const int index = ((n * conv.out_h + oh) * conv.out_w + ow) * geometry.output_channel + oc;
          ASSERT_EQ(static_cast<int>(output[index]), static_cast<int>(ReferenceOutput(conv, n, oh, ow, oc)))
            << "batch " << n << ", output row " << oh << ", column " << ow << ", channel " << oc;
        }
      }
    }
  }
}

struct NearestEvenCase {
  int32_t value;
  int32_t multiplier;
  int32_t left_shift;
  int32_t right_shift;
  int32_t expected;
};

// value, multiplier, left shift, right shift (non-positive) and the expected result: ties, saturation in both shift
// directions, and the zero product.
const NearestEvenCase kNearestEvenCases[] = {
  {1, kOneHalf, 0, 0, 0},          {3, kOneHalf, 0, 0, 2},          {5, kOneHalf, 0, 0, 2},
  {2, kOneHalf, 0, 0, 1},          {-1, kOneHalf, 0, 0, 0},         {-3, kOneHalf, 0, 0, -2},
  {-5, kOneHalf, 0, 0, -2},        {1, 3 * (1 << 29), 0, 0, 1},     {1, 3 * (1 << 29), 0, -2, 0},
  {1, 1 << 29, 0, 0, 0},           {1, 1 << 29, 1, 0, 0},           {1, 1 << 29, 2, 0, 1},
  {7, kOneHalf, 0, -1, 2},         {1, kOneHalf, 0, -31, 0},        {1, kOneHalf, 0, -32, 0},
  {1, kOneHalf, 31, 0, kOneHalf},  {1, kOneHalf, 32, 0, INT32_MAX}, {0, kOneHalf, 40, 0, 0},
  {1, kOneHalf, 40, 0, INT32_MAX}, {1, kOneHalf, 70, 0, INT32_MAX}, {-1, kOneHalf, 70, 0, INT32_MIN},
  {3, -kOneHalf, 0, 0, -2},        {-3, kOneHalf, 0, 0, -2},
};

// The largest int32 operands and extreme shifts: the product stays inside int64, and the result saturates instead of
// wrapping.
const NearestEvenCase kNearestEvenExtremeCases[] = {
  {INT32_MIN, INT32_MIN, 0, 0, INT32_MAX},
  {INT32_MAX, INT32_MAX, 0, 0, INT32_MAX - 1},
  {INT32_MIN, INT32_MIN, 0, -31, 1},
  {INT32_MAX, INT32_MAX, 0, -32, 0},
  {INT32_MIN, INT32_MAX, 0, -31, -1},
  {INT32_MAX, INT32_MIN, 0, -31, -1},
  {INT32_MIN, INT32_MIN, 31, 0, INT32_MAX},
  {INT32_MAX, INT32_MIN, 40, 0, INT32_MIN},
  {INT32_MIN, INT32_MAX, 40, 0, INT32_MIN},
  {INT32_MIN, INT32_MIN, 100, 0, INT32_MAX},
  {INT32_MIN, INT32_MAX, 100, 0, INT32_MIN},
  {0, INT32_MIN, 100, 0, 0},
  {1, 1 << 29, 32, 0, 1 << 30},
};

template <unsigned int N>
void CheckNearestEvenCases(const NearestEvenCase (&cases)[N]) {
  for (const auto &item : cases) {
    EXPECT_EQ(
      MultiplyByQuantizedMultiplierToNearestEven(item.value, item.multiplier, item.left_shift, item.right_shift),
      item.expected)
      << "value " << item.value << ", multiplier " << item.multiplier << ", left shift " << item.left_shift
      << ", right shift " << item.right_shift;
  }
}

}  // namespace

TEST_F(ConvInt8LowMemoryTest, KnownAnswer) {
  const ConvGeometry geometry = {"1x1", 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0};
  const QuantStyle style = {"per-tensor", false, false, false, false, ActType_No};
  QuantizedConv conv;
  InitQuantizedConv(&conv, geometry, style);
  // The real multiplier is 0.5 * 0.25 / 0.25, one half, which is an exact Q31 multiplier.
  conv.input = {23, -101};
  conv.input_quant[0] = {0.5f, 2};
  conv.filter = {1};
  conv.filter_quant[0] = {0.25f, 0};
  conv.output_quant[0] = {0.25f, 0};
  SetQuantMultiplier(&conv, 0);
  SetActivationRange(&conv);
  ASSERT_EQ(conv.multiplier[0], kOneHalf);
  ASSERT_EQ(conv.left_shift[0], 0);
  ASSERT_EQ(conv.right_shift[0], 0);
  // The accumulators are 23 - 2 = 21 and -101 - 2 = -103. Halves round away from zero, or to the even neighbour.
  const KernelKind kinds[] = {KernelKind::kConv2D, KernelKind::kConv1D, KernelKind::kConv1DSingleBatch,
                              KernelKind::kConv3x3};
  for (const auto kind : kinds) {
    SCOPED_TRACE(static_cast<int>(kind));
    conv.nearest_even = false;
    std::vector<int8_t> output = RunKernel(kind, conv);
    ASSERT_EQ(output.size(), conv.input.size());
    ASSERT_EQ(static_cast<int>(output[0]), 11);
    ASSERT_EQ(static_cast<int>(output[1]), -51);
    conv.nearest_even = true;
    output = RunKernel(kind, conv);
    ASSERT_EQ(static_cast<int>(output[0]), 10);
    ASSERT_EQ(static_cast<int>(output[1]), -52);
  }
}

TEST_F(ConvInt8LowMemoryTest, Conv2D) {
  std::mt19937 rng(kRandomSeed);
  for (const auto &geometry : kConv2DGeometries) {
    for (const auto &style : kQuantStyles) {
      SCOPED_TRACE(std::string(geometry.name) + ", " + style.name);
      QuantizedConv conv;
      InitQuantizedConv(&conv, geometry, style);
      BuildQuantizedConv(&conv, style, &rng);
      CheckAgainstReference(conv, RunKernel(KernelKind::kConv2D, conv));
    }
  }
}

TEST_F(ConvInt8LowMemoryTest, Conv1D) {
  std::mt19937 rng(kRandomSeed);
  for (const auto &geometry : kConv1DGeometries) {
    for (const auto &style : kQuantStyles) {
      SCOPED_TRACE(std::string(geometry.name) + ", " + style.name);
      QuantizedConv conv;
      InitQuantizedConv(&conv, geometry, style);
      BuildQuantizedConv(&conv, style, &rng);
      const std::vector<int8_t> output = RunKernel(KernelKind::kConv1D, conv);
      CheckAgainstReference(conv, output);
      EXPECT_EQ(RunKernel(KernelKind::kConv2D, conv), output);

      const int input_plane = geometry.input_h * geometry.input_w * geometry.input_channel;
      const int output_plane = conv.out_h * conv.out_w * geometry.output_channel;
      for (int n = 0; n < geometry.batch; n++) {
        int32_t single_input_shape[kShapeSize];
        int32_t single_output_shape[kShapeSize];
        std::copy(conv.input_shape, conv.input_shape + kShapeSize, single_input_shape);
        std::copy(conv.output_shape, conv.output_shape + kShapeSize, single_output_shape);
        single_input_shape[kNHWC_N] = 1;
        single_output_shape[kNHWC_N] = 1;
        std::vector<int8_t> single_output(output_plane);
        InvokeKernel(KernelKind::kConv1DSingleBatch, conv, conv.input.data() + n * input_plane, single_output.data(),
                     single_input_shape, single_output_shape);
        EXPECT_TRUE(std::equal(single_output.begin(), single_output.end(), output.begin() + n * output_plane))
          << "batch " << n;
      }
    }
  }
}

TEST_F(ConvInt8LowMemoryTest, Conv3x3) {
  std::mt19937 rng(kRandomSeed);
  std::vector<ConvGeometry> geometries = {kUnknownPlaneGeometry};
  geometries.insert(geometries.end(), std::begin(kLeNetGeometries), std::end(kLeNetGeometries));
  const auto is_square_3x3 = [](const ConvGeometry &geometry) {
    return geometry.kernel_h == kSquareKernelSize && geometry.kernel_w == kSquareKernelSize;
  };
  std::copy_if(std::begin(kConv2DGeometries), std::end(kConv2DGeometries), std::back_inserter(geometries),
               is_square_3x3);
  for (const auto &geometry : geometries) {
    for (const auto &style : kQuantStyles) {
      SCOPED_TRACE(std::string(geometry.name) + ", " + style.name);
      QuantizedConv conv;
      InitQuantizedConv(&conv, geometry, style);
      BuildQuantizedConv(&conv, style, &rng);
      CheckAgainstReference(conv, RunKernel(KernelKind::kConv3x3, conv));
      EXPECT_EQ(RunKernel(KernelKind::kConv3x3, conv), RunKernel(KernelKind::kConv2D, conv));
    }
  }
}

TEST_F(ConvInt8LowMemoryTest, RequantMatchesReference) {
  // left_shift keeps value * 2^left_shift inside int32 for every value below.
  const int32_t values[] = {0, 1, -1, 2, -2, 3, -3, 5, -5, 1023, -1024, 1 << 20, -(1 << 20), (1 << 26) - 1, -(1 << 26)};
  const int32_t multipliers[] = {1, 3, 7, 255, 1 << 20, 1 << 29, kOneHalf, kOneHalf + 12345, -(1 << 29), -kOneHalf};
  const int32_t shifts[][2] = {{0, 0}, {0, -1}, {0, -17}, {0, -31}, {0, -32}, {1, -1}, {3, -3}};
  for (const int32_t value : values) {
    for (const int32_t multiplier : multipliers) {
      for (const auto &shift : shifts) {
        ASSERT_EQ(MultiplyByQuantizedMultiplier(value, multiplier, shift[0], shift[1]),
                  ReferenceRequant(value, multiplier, shift[0], shift[1]))
          << "value " << value << ", multiplier " << multiplier << ", left shift " << shift[0] << ", right shift "
          << shift[1];
      }
    }
  }
}

TEST_F(ConvInt8LowMemoryTest, NearestEvenRequant) {
  CheckNearestEvenCases(kNearestEvenCases);
  CheckNearestEvenCases(kNearestEvenExtremeCases);
  const int32_t values[] = {0, 1, -1, 2, -2, 3, -3, 5, -5, 1023, -1024, 1 << 20, -(1 << 20), (1 << 26) - 1, -(1 << 26)};
  const int32_t multipliers[] = {1, 3, 7, 255, 1 << 20, 1 << 29, kOneHalf, kOneHalf + 12345, -(1 << 29), -kOneHalf};
  // Every right shift below keeps 31 - left_shift - right_shift at 62 or below, where the reference applies.
  const int32_t shifts[][2] = {{0, 0}, {0, -1}, {0, -17}, {0, -31}, {1, -1}, {3, -3}, {31, 0}, {33, 0}};
  for (const int32_t value : values) {
    for (const int32_t multiplier : multipliers) {
      for (const auto &shift : shifts) {
        ASSERT_EQ(MultiplyByQuantizedMultiplierToNearestEven(value, multiplier, shift[0], shift[1]),
                  ReferenceNearestEven(value, multiplier, shift[0], shift[1]))
          << "value " << value << ", multiplier " << multiplier << ", left shift " << shift[0] << ", right shift "
          << shift[1];
      }
    }
  }
}

}  // namespace mindspore
