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
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nnacl_c/fp32/conv_common_fp32_low_memory.h"

namespace mindspore {

class ConvLowMemoryFp32Test : public ::testing::Test {
 public:
  ConvLowMemoryFp32Test() {}
};

namespace {

const unsigned int kRandomSeed = 11u;
const int kShapeSize = 4;
// ConvFp32LowMemory computes 12 outputs at a time, the row2col buffer holds one such tile.
const int kTileSize = 12;
const float kTolerance = 1e-5f;
const float kDataLimit = 2.0f;
const float kBiasLimit = 1.0f;
const float kRelu6UpperBound = 6.0f;
const float kLeakyAlpha = 0.1f;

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

// The second one has 15 outputs per batch, so that the last tile of every batch is incomplete.
const ConvGeometry kConvGeometries[] = {
  {"1x1", 1, 5, 5, 4, 6, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0},
  {"3x3, same padding, batch 2", 2, 3, 5, 2, 3, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
  {"3x3, stride 2", 1, 9, 10, 2, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0},
  {"3x3, dilation 2", 1, 8, 7, 2, 3, 3, 3, 1, 1, 2, 2, 4, 4, 2, 2},
  {"3x3, padding at the bottom and right only", 1, 6, 5, 3, 4, 3, 3, 1, 1, 1, 1, 2, 2, 0, 0},
  {"5x5, batch 3", 3, 6, 6, 2, 3, 5, 5, 1, 1, 1, 1, 4, 4, 2, 2},
};

struct ActStyle {
  const char *name;
  ActType act_type;
  float leaky_alpha;
};

const ActStyle kActStyles[] = {
  {"no activation", ActType_No, 0.0f},
  {"relu", ActType_Relu, 0.0f},
  {"relu6", ActType_Relu6, 0.0f},
  {"leaky relu", ActType_LeakyRelu, kLeakyAlpha},
};

// Conv1D geometries: a single batch and a single row, only pad_left precedes the input.
struct Conv1DCase {
  const char *name;
  int input_w;
  int input_channel;
  int output_channel;
  int kernel_w;
  int stride_w;
  int dilation_w;
  int pad_left;
  bool with_bias;
  ActType act_type;
  float leaky_alpha;
};

const Conv1DCase kConv1DCases[] = {
  {"kernel 3, left padding, relu", 10, 3, 4, 3, 1, 1, 1, true, ActType_Relu, 0.0f},
  {"kernel 4, stride 2, dilation 2, no bias", 13, 2, 5, 4, 2, 2, 0, false, ActType_No, 0.0f},
  {"stride 2, left padding, relu6", 9, 1, 3, 3, 2, 1, 1, true, ActType_Relu6, 0.0f},
  {"left padding, leaky relu", 7, 4, 2, 3, 1, 1, 1, true, ActType_LeakyRelu, kLeakyAlpha},
  {"kernel 2, stride 3, no bias, leaky relu", 12, 2, 3, 2, 3, 1, 0, false, ActType_LeakyRelu, 3 * kLeakyAlpha},
};

// One conv with its tensors. It owns the memory that param points into, so it must not be copied or moved once
// InitFloatConv has run.
struct FloatConv {
  ConvGeometry geometry;
  int out_h;
  int out_w;
  std::vector<float> input;
  std::vector<float> filter;
  std::vector<float> bias;
  ConvParameter param = {};
};

int TapNum(const ConvGeometry &geometry) { return geometry.kernel_h * geometry.kernel_w; }

int ConvOutputDim(int input, int pad, int kernel, int dilation, int stride) {
  return (input + pad - dilation * (kernel - 1) - 1) / stride + 1;
}

int OutputSize(const FloatConv &conv) {
  return conv.geometry.batch * conv.out_h * conv.out_w * conv.geometry.output_channel;
}

void InitFloatConv(FloatConv *conv, const ConvGeometry &geometry) {
  *conv = FloatConv{};
  conv->geometry = geometry;
  conv->out_h =
    ConvOutputDim(geometry.input_h, geometry.pad_h, geometry.kernel_h, geometry.dilation_h, geometry.stride_h);
  conv->out_w =
    ConvOutputDim(geometry.input_w, geometry.pad_w, geometry.kernel_w, geometry.dilation_w, geometry.stride_w);
  ASSERT_GT(conv->out_h, 0);
  ASSERT_GT(conv->out_w, 0);
  conv->input.assign(geometry.batch * geometry.input_h * geometry.input_w * geometry.input_channel, 0.0f);
  conv->filter.assign(geometry.output_channel * TapNum(geometry) * geometry.input_channel, 0.0f);
  conv->bias.assign(geometry.output_channel, 0.0f);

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
}

void BuildFloatConv(FloatConv *conv, std::mt19937 *rng) {
  std::uniform_real_distribution<float> data_dist(-kDataLimit, kDataLimit);
  std::uniform_real_distribution<float> bias_dist(-kBiasLimit, kBiasLimit);
  std::generate(conv->input.begin(), conv->input.end(), [&]() { return data_dist(*rng); });
  std::generate(conv->filter.begin(), conv->filter.end(), [&]() { return data_dist(*rng); });
  std::generate(conv->bias.begin(), conv->bias.end(), [&]() { return bias_dist(*rng); });
}

double Activate(double value, const ActStyle &act) {
  if (act.act_type == ActType_Relu) {
    return std::max(value, 0.0);
  }
  if (act.act_type == ActType_Relu6) {
    return std::min(std::max(value, 0.0), static_cast<double>(kRelu6UpperBound));
  }
  if (act.act_type == ActType_LeakyRelu && value < 0.0) {
    return value * act.leaky_alpha;
  }
  return value;
}

// Direct NHWC convolution on the row-major filter [oc][kh][kw][ic], with double accumulators.
double ReferenceOutput(const FloatConv &conv, int n, int oh, int ow, int oc, bool with_bias) {
  const ConvGeometry &geometry = conv.geometry;
  double value = with_bias ? conv.bias[oc] : 0.0;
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
      const float *x =
        conv.input.data() + ((n * geometry.input_h + h_in) * geometry.input_w + w_in) * geometry.input_channel;
      const float *f =
        conv.filter.data() + ((oc * geometry.kernel_h + kh) * geometry.kernel_w + kw) * geometry.input_channel;
      for (int c = 0; c < geometry.input_channel; c++) {
        value += static_cast<double>(x[c]) * f[c];
      }
    }
  }
  return value;
}

void CheckAgainstReference(const FloatConv &conv, const std::vector<float> &output, const ActStyle &act,
                           bool with_bias) {
  ASSERT_EQ(output.size(), static_cast<size_t>(OutputSize(conv)));
  const ConvGeometry &geometry = conv.geometry;
  for (int n = 0; n < geometry.batch; n++) {
    for (int oh = 0; oh < conv.out_h; oh++) {
      for (int ow = 0; ow < conv.out_w; ow++) {
        for (int oc = 0; oc < geometry.output_channel; oc++) {
          const int index = ((n * conv.out_h + oh) * conv.out_w + ow) * geometry.output_channel + oc;
          const double expected = Activate(ReferenceOutput(conv, n, oh, ow, oc, with_bias), act);
          ASSERT_NEAR(static_cast<double>(output[index]), expected, kTolerance * (1.0 + std::fabs(expected)))
            << "batch " << n << ", output row " << oh << ", column " << ow << ", channel " << oc;
        }
      }
    }
  }
}

// The 1D kernels take NHWC shapes of a single batch and a single row.
void SetPlaneShape(int32_t *shape, int width, int channel) {
  shape[kNHWC_N] = 1;
  shape[kNHWC_H] = 1;
  shape[kNHWC_W] = width;
  shape[kNHWC_C] = channel;
}

}  // namespace

TEST_F(ConvLowMemoryFp32Test, Conv2D) {
  std::mt19937 rng(kRandomSeed);
  for (const auto &geometry : kConvGeometries) {
    for (const auto &act : kActStyles) {
      for (const bool with_bias : {true, false}) {
        SCOPED_TRACE(std::string(geometry.name) + ", " + act.name + (with_bias ? ", with bias" : ", without bias"));
        FloatConv conv;
        InitFloatConv(&conv, geometry);
        BuildFloatConv(&conv, &rng);
        conv.param.act_type_ = act.act_type;
        conv.param.leaky_alpha_ = act.leaky_alpha;
        std::vector<float> output(OutputSize(conv), 0.0f);
        std::vector<float> row2col(TapNum(geometry) * geometry.input_channel * kTileSize, 0.0f);
        ConvFp32LowMemory(conv.input.data(), row2col.data(), conv.filter.data(), with_bias ? conv.bias.data() : nullptr,
                          output.data(), &conv.param);
        CheckAgainstReference(conv, output, act, with_bias);
      }
    }
  }
}

TEST_F(ConvLowMemoryFp32Test, Conv1D) {
  std::mt19937 rng(kRandomSeed);
  for (const auto &item : kConv1DCases) {
    SCOPED_TRACE(item.name);
    const ActStyle act = {item.name, item.act_type, item.leaky_alpha};
    // Only the width is convolved: input_h and kernel_h are 1, and there is no vertical stride or padding.
    const ConvGeometry geometry = {item.name,
                                   1,
                                   1,
                                   item.input_w,
                                   item.input_channel,
                                   item.output_channel,
                                   1,
                                   item.kernel_w,
                                   1,
                                   item.stride_w,
                                   1,
                                   item.dilation_w,
                                   0,
                                   item.pad_left,
                                   0,
                                   item.pad_left};
    FloatConv conv;
    InitFloatConv(&conv, geometry);
    BuildFloatConv(&conv, &rng);
    const float *bias = item.with_bias ? conv.bias.data() : nullptr;
    const int output_size = OutputSize(conv);
    int32_t input_shape[kShapeSize];
    int32_t output_shape[kShapeSize];
    SetPlaneShape(input_shape, item.input_w, item.input_channel);
    SetPlaneShape(output_shape, conv.out_w, item.output_channel);

    Conv1DInferParameter32 conv_param32 = {};
    conv_param32.kernel_w_ = item.kernel_w;
    conv_param32.stride_w_ = item.stride_w;
    conv_param32.dilation_w_ = item.dilation_w;
    conv_param32.pad_l_ = item.pad_left;
    conv_param32.act_type_ = item.act_type;
    conv_param32.leaky_alpha_ = item.leaky_alpha;
    std::vector<float> output32(output_size, 0.0f);
    Conv1DFp32LowMemory32(conv.input.data(), conv.filter.data(), bias, output32.data(), input_shape, output_shape,
                          conv_param32);

    uint8_t input_shape_u8[kShapeSize];
    uint8_t output_shape_u8[kShapeSize];
    for (int i = 0; i < kShapeSize; i++) {
      input_shape_u8[i] = static_cast<uint8_t>(input_shape[i]);
      output_shape_u8[i] = static_cast<uint8_t>(output_shape[i]);
    }
    Conv1DInferParameter conv_param = {};
    conv_param.kernel_w_ = static_cast<uint8_t>(item.kernel_w);
    conv_param.stride_w_ = static_cast<uint8_t>(item.stride_w);
    conv_param.dilation_w_ = static_cast<uint8_t>(item.dilation_w);
    conv_param.pad_l_ = static_cast<uint8_t>(item.pad_left);
    conv_param.act_type_ = item.act_type;
    conv_param.leaky_alpha_ = item.leaky_alpha;
    std::vector<float> output(output_size, 0.0f);
    Conv1DFp32LowMemory(conv.input.data(), conv.filter.data(), bias, output.data(), input_shape_u8, output_shape_u8,
                        conv_param);

    CheckAgainstReference(conv, output, act, item.with_bias);
    EXPECT_EQ(output32, output);
  }
}

}  // namespace mindspore
