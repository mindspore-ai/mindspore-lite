/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>
#include "nnacl_c/int8/conv1x1_int8.h"
#include "nnacl_c/int8/matmul_int8.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/quantize.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/int8/pack_int8.h"
#include "nnacl_c/fp32/pack_fp32.h"
#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkConv1x1Int8Test : public ::testing::Test {};

void CheckConv1x1(bool optimized, const std::vector<float> &input, const std::vector<float> &benchmark,
                  double tolerance) {
  constexpr int kRows = 16;
  constexpr int kChannels = 2;
  ASSERT_EQ(input.size(), static_cast<size_t>(kRows));
  ASSERT_EQ(benchmark.size(), static_cast<size_t>(kRows * kChannels));
  std::vector<float> nhwc(input.size());
  PackNCHWToNHWCFp32(input.data(), nhwc.data(), 1, kRows, 1, 0, 1);
  std::vector<int8_t> quantized(input.size());
  ASSERT_EQ(DoQuantizeFp32ToInt8(nhwc.data(), quantized.data(), 0.007843137718737125397f, 127, kRows, -128, 127),
            NNACL_OK);
  std::vector<int8_t> packed(kRows * 16, 0);
  std::vector<int8_t> weights(16 * 4, 0);
  std::vector<int32_t> sums(kRows);
  std::vector<int8_t> result(benchmark.size());
  std::array<int32_t, 16> bias = {-16122, -16118};
  std::array<int32_t, 16> left{};
  std::array<int32_t, 16> right = {-6, -7};
  std::array<int32_t, 16> multiplier = {1082196597, 1782858082};
  std::array<int32_t, 16> filter_zp{};
  QuantArg output_quant = {0.005858939141035079956f, 127};
  int32_t minimum = -128;
  int32_t maximum = 127;
  ConvParameter param{};
  param.output_channel_ = kChannels;
  param.conv_quant_arg_.filter_arg_num_ = kChannels;
  param.conv_quant_arg_.output_quant_args_ = &output_quant;
  param.conv_quant_arg_.out_act_min_ = &minimum;
  param.conv_quant_arg_.out_act_max_ = &maximum;
  // Each output channel has one nonzero coefficient in a 4- or 16-element depth tile.
  weights[0] = 127;
  if (optimized) {
    weights[4] = 127;
    PackInput4x4AndInputSumPert(quantized.data(), packed.data(), sums.data(), 1, kRows, 1);
    Conv1x1Int8Opt(packed.data(), weights.data(), result.data(), sums.data(), bias.data(), kRows, kChannels, 4,
                   left.data(), right.data(), multiplier.data(), &param, MatMulInt8_4x16_r, filter_zp.data());
  } else {
    weights[16] = 127;
    RowMajor2Row16x4MajorInt8(quantized.data(), packed.data(), kRows, 1);
    PackInputSum16x4PerLayer(packed.data(), sums.data(), 1, kRows, 16);
    Conv1x1Int8(packed.data(), weights.data(), result.data(), sums.data(), bias.data(), kRows, kChannels, 16,
                left.data(), right.data(), multiplier.data(), &param, filter_zp.data());
  }
  std::vector<float> dequantized(result.size());
  std::vector<float> output(result.size());
  ASSERT_EQ(DoDequantizeInt8ToFp32(result.data(), dequantized.data(), output_quant.scale_, 127, result.size()),
            NNACL_OK);
  PackNHWCToNCHWFp32(dequantized.data(), output.data(), 1, kRows, kChannels, 0, 1);
  ASSERT_GT(get_cosine_similarity(output.data(), benchmark.data(), benchmark.size()), tolerance);
}

TEST_F(HiSparkConv1x1Int8Test, Conv1x1Int8Test_01) {
  std::vector<float> input = {-1.717226, -1.215893, -1.784863, -1.306111, -1.507402, -1.804721, -1.227859, -1.902183,
                              -1.000000, -1.795870, -1.787153, -1.942886, -1.641869, -1.748046, -1.791547, -2.000000};
  std::vector<float> benchmark = {-1.282793, -0.908290, -1.333319, -0.975684, -1.126052, -1.348153, -0.917229,
                                  -1.420959, -0.747015, -1.341541, -1.335029, -1.451364, -1.226500, -1.305816,
                                  -1.338312, -1.494030, -1.056665, -0.748178, -1.098284, -0.803693, -0.927554,
                                  -1.110503, -0.755541, -1.170475, -0.615332, -1.105057, -1.099693, -1.195521,
                                  -1.010295, -1.075630, -1.102397, -1.230665};
  CheckConv1x1(false, input, benchmark, 0.9999);
}

TEST_F(HiSparkConv1x1Int8Test, Conv1x1Int8Test_02) {
  std::vector<float> input = {-1.717226, -1.215893, -1.784863, -1.306111, -1.507402, -1.804721, -1.227859, -1.902183,
                              -1.000000, -1.795870, -1.787153, -1.942886, -1.641869, -1.748046, -1.791547, -2.000000};
  std::vector<float> benchmark = {-1.282793, -0.908290, -1.333319, -0.975684, -1.126052, -1.348153, -0.917229,
                                  -1.420959, -0.747015, -1.341541, -1.335029, -1.451364, -1.226500, -1.305816,
                                  -1.338312, -1.494030, -1.056665, -0.748178, -1.098284, -0.803693, -0.927554,
                                  -1.110503, -0.755541, -1.170475, -0.615332, -1.105057, -1.099693, -1.195521,
                                  -1.010295, -1.075630, -1.102397, -1.230665};
  CheckConv1x1(true, input, benchmark, 0.969);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
