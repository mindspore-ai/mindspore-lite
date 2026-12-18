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
#include <iostream>
#include <cmath>
#include "nnacl_c/int8/l2_norm_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/errorcode.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkL2NormInt8Test : public ::testing::Test {
 public:
  HiSparkL2NormInt8Test() {}
};

TEST_F(HiSparkL2NormInt8Test, Testcase01) {
  std::vector<float> input = {-0.270712, 0.104848,  0.250528,  -0.925200, 0.567144,  -1.040180, -0.153676, 0.789852,
                              -1.226216, -0.948007, -0.569654, -0.977150, -0.770632, -0.033711, -1.032859, 1.142427,
                              -0.609778, 1.469416,  1.492679,  0.707125,  -1.858490, -1.370624, -0.330106, -1.515290};
  std::vector<float> benchmark = {-0.180594, 0.069164,  0.165225,  -0.595577, 0.219019,  -0.407298,
                                  -0.061479, 0.311237,  -0.326607, -0.257443, -0.157540, -0.265128,
                                  -0.257443, -0.015370, -0.341976, 0.384243,  -0.142170, 0.341976,
                                  0.349661,  0.165225,  -0.368873, -0.272813, -0.061479, -0.295867};
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input.data(), quant_input.data(), 0.01314183976501226425, 13, 24, -128, 127); }
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormQuantArg param = {{0.0131418, 13}, {0.00384243, 27}, 66624, 15};
    const L2NormParameter l2_norm_param = {{"", 88, 1, 0}, 1e-06, {2}, 1, 24, in_shape, 3, (ActType)(0), 1};
    L2NormalizationInt8(quant_input.data(), quant_output.data(), &l2_norm_param, &param, 0, 6);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.003842431819066405296, 27, 24); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

TEST_F(HiSparkL2NormInt8Test, Testcase02) {
  std::vector<float> input = {-0.270712, 0.104848,  0.250528,  -0.925200, 0.567144,  -1.040180, -0.153676, 0.789852,
                              -1.226216, -0.948007, -0.569654, -0.977150, -0.770632, -0.033711, -1.032859, 1.142427,
                              -0.609778, 1.469416,  1.492679,  0.707125,  -1.858490, -1.370624, -0.330106, -1.515290};
  std::vector<float> benchmark = {-0.273843, 0.112027,  0.248948,  -0.921107, 0.398317,  -0.728172,
                                  -0.112027, 0.553909,  -0.641041, -0.491672, -0.298737, -0.510343,
                                  -0.448106, -0.024895, -0.603699, 0.665936,  -0.267619, 0.641041,
                                  0.647264,  0.311185,  -0.672159, -0.491672, -0.118250, -0.547685};
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input.data(), quant_input.data(), 0.01314183976501226425, 13, 24, -128, 127); }
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormQuantArg param = {{0.0131418, 13}, {0.0062237, 20}, 41133, 15};
    const L2NormParameter l2_norm_param = {{"", 88, 1, 0}, 1e-06, {2}, 1, 24, in_shape, 3, (ActType)(0), 2};
    L2NormalizationInt8(quant_input.data(), quant_output.data(), &l2_norm_param, &param, 0, 6);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.006223696283996105194, 20, 24); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

TEST_F(HiSparkL2NormInt8Test, Testcase03) {
  std::vector<float> input = {-0.270712, 0.104848,  0.250528,  -0.925200, 0.567144,  -1.040180, -0.153676, 0.789852,
                              -1.226216, -0.948007, -0.569654, -0.977150, -0.770632, -0.033711, -1.032859, 1.142427,
                              -0.609778, 1.469416,  1.492679,  0.707125,  -1.858490, -1.370624, -0.330106, -1.515290};
  std::vector<float> benchmark = {-0.131387, 0.048175,  0.258394,  -0.341606, 0.271533,  -0.499270,
                                  -0.162044, 0.297810,  -0.595620, -0.451095, -0.578102, -0.359124,
                                  -0.240876, -0.017518, -0.359124, 0.341606,  -0.188321, 0.508029,
                                  0.521168,  0.210219,  -0.569343, -0.477372, -0.118248, -0.451095};
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input.data(), quant_input.data(), 0.01314183976501226425, 13, 24, -128, 127); }
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormQuantArg param = {{0.0131418, 13}, {0.00437956, 8}, 58453, 15};
    const L2NormParameter l2_norm_param = {{"", 88, 1, 0}, 1e-06, {1}, 1, 24, in_shape, 3, (ActType)(0), 1};
    L2NormalizationWithAxisInt8(quant_input.data(), quant_output.data(), &l2_norm_param, &param, 1, 3, 4, 2, 0, 8);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.004379560239613056183, 8, 24); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

TEST_F(HiSparkL2NormInt8Test, Testcase04) {
  std::vector<float> input = {-0.270712, 0.104848,  0.250528,  -0.925200, 0.567144,  -1.040180, -0.153676, 0.789852,
                              -1.226216, -0.948007, -0.569654, -0.977150, -0.770632, -0.033711, -1.032859, 1.142427,
                              -0.609778, 1.469416,  1.492679,  0.707125,  -1.858490, -1.370624, -0.330106, -1.515290};
  std::vector<float> benchmark = {-0.199881, 0.079953,  0.393100,  -0.592981, 0.413088,  -0.732898,
                                  -0.253183, 0.506366,  -0.892804, -0.672934, -0.892804, -0.626295,
                                  -0.366449, -0.026651, -0.559668, 0.559668,  -0.286497, 0.732898,
                                  0.806188,  0.353124,  -0.886141, -0.679597, -0.179893, -0.752887};
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input.data(), quant_input.data(), 0.01369605120271444321, 12, 24, -128, 127); }
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormQuantArg param = {{0.0131418, 13}, {0.00666271, 6}, 38423, 15};
    const L2NormParameter l2_norm_param = {{"", 88, 1, 0}, 1e-06, {1}, 1, 24, in_shape, 3, (ActType)(0), 2};
    L2NormalizationWithAxisInt8(quant_input.data(), quant_output.data(), &l2_norm_param, &param, 1, 3, 4, 2, 0, 8);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.006662712898105382919, 6, 24); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.999);
}

TEST_F(HiSparkL2NormInt8Test, Testcase05) {
  // p=0 defaults to L2. Only unsupported orders take the invalid-parameter path.
  int shape[] = {2, 3, 4};
  L2NormParameter param = {};
  param.shape_ = shape;
  param.shape_num_ = 3;
  param.p_ = 3;
  const L2NormQuantArg quant = {{0.0131418f, 13}, {0.0062237f, 20}, 41133, 15};
  std::vector<int8_t> input(24, 1), output(24);
  ASSERT_EQ(L2NormalizationInt8(input.data(), output.data(), &param, &quant, 0, 6), NNACL_PARAM_INVALID);
}

TEST_F(HiSparkL2NormInt8Test, Testcase06) {
  // p=0 defaults to L2. Only unsupported orders take the invalid-parameter path.
  int shape[] = {2, 3, 4};
  L2NormParameter param = {};
  param.shape_ = shape;
  param.shape_num_ = 3;
  param.p_ = 3;
  const L2NormQuantArg quant = {{0.0131418f, 13}, {0.0062237f, 20}, 41133, 15};
  std::vector<int8_t> input(24, 1), output(24);
  ASSERT_EQ(L2NormalizationWithAxisInt8(input.data(), output.data(), &param, &quant, 1, 3, 4, 2, 0, 8),
            NNACL_PARAM_INVALID);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
