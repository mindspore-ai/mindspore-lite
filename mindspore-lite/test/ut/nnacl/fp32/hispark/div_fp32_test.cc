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
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>
#include "nnacl_c/fp32/div_fp32.h"
#include "nnacl_c/errorcode.h"
#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkDivFp32Test : public ::testing::Test {};

TEST_F(HiSparkDivFp32Test, ElementDiv_2D) {
  std::vector<float> input = {0.299974024, 0.186191648, 0.326345801, 0.86019206, 0.207541868, 0.751239538};
  std::vector<float> weight = {0.815279007, 0.386218011, 0.0959699973, 0.445757002, 0.530713975, 0.538671017};
  std::vector<float> benchmark = {0.367940, 0.482089, 3.400498, 1.929733, 0.391062, 1.394617};
  std::vector<float> output(2 * 3);

  ASSERT_EQ(ElementDiv(input.data(), weight.data(), output.data(), 6), NNACL_OK);
  const int shape = 2 * 3;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementDiv_4D) {
  std::vector<float> input = {-1.30601823,  -1.57272756,  -0.306518167, 0.563910842, -2.47051382, -0.293248832,
                              -0.663388729, -0.897345483, 1.26238596,   3.07350969,  3.66221285,  -2.02927399};
  std::vector<float> weight = {0.543879986, -0.457354993, -4.3661418,  0.569822013, 2.14268398,  2.05824208,
                               2.83203912,  -1.69885194,  -1.46168995, 2.47010589,  -3.35419393, -3.89117503};
  std::vector<float> benchmark = {-2.401299, 3.438746, 0.070203,  0.989626, -1.153000, -0.142475,
                                  -0.234244, 0.528207, -0.863648, 1.244283, -1.091831, 0.521507};
  std::vector<float> output(2 * 3 * 2 * 1);

  ASSERT_EQ(ElementDiv(input.data(), weight.data(), output.data(), 12), NNACL_OK);
  const int shape = 2 * 3 * 2 * 1;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, BroadcastDiv) {
  ArithmeticParameter arithmetic_parameter = {{"", 47, 1, 0}, true,      3,         0,  {6, 3, 2}, 36,
                                              {1, 1, 2},      2,         {6, 3, 2}, 36, {6, 2, 1}, {2, 2, 1},
                                              {6, 2, 1},      {1, 1, 1}, {6, 3, 1}};
  const int out_shape = 6 * 3 * 2;
  std::vector<float> in0 = {-2.68091178, -4.56682587, 0.653561413,  2.84228969,  -3.54261351, -0.955345452,
                            -1.19226563, -2.19392562, 0.226872265,  1.5828141,   -1.85371876, 1.35508025,
                            -4.7268362,  -1.64153826, -3.7680881,   1.30974746,  -4.90644217, 1.54317796,
                            3.24597573,  1.05670679,  -1.55246806,  4.36194277,  -3.84898782, 4.90084553,
                            -1.80581427, -4.00777674, -0.267148823, -1.94077063, 1.52568209,  2.64158034,
                            -1.95192122, -4.36198807, -0.725923717, 4.50200558,  -4.12143183, -1.71757936};
  std::vector<float> in1 = {1.90867603, 4.1007309};
  std::vector<float> tile0;
  tile0.resize(out_shape, 0.0f);
  std::vector<float> tile1;
  tile1.resize(out_shape, 0.0f);
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {-1.40459239,  -1.11366141,  0.342416108,  0.693117797, -1.856058,    -0.232969552,
                                  -0.624655843, -0.53500843,  0.118863687,  0.385983407, -0.971206605, 0.330448478,
                                  -2.47650003,  -0.400303811, -1.97418952,  0.319393665, -2.57059979,  0.376317769,
                                  1.70064259,   0.25768742,   -0.813374341, 1.06369889,  -2.01657462,  1.19511509,
                                  -0.946108341, -0.977332294, -0.139965519, -0.47327432, 0.799340546,  0.644173026,
                                  -1.02265716,  -1.06370986,  -0.380328417, 1.09785438,  -2.15931439,  -0.418847144};

  ASSERT_EQ(
    BroadcastDiv(in0.data(), in1.data(), tile0.data(), tile1.data(), output.data(), out_shape, &arithmetic_parameter),
    NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementDivRelu) {
  std::vector<float> in0 = {4, 8};
  std::vector<float> in1 = {2, -1};
  const int out_shape = 2 * 1;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {2, 0};

  ASSERT_EQ(ElementDivRelu(in0.data(), in1.data(), output.data(), out_shape), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementDivRelu6) {
  std::vector<float> in0 = {4, 8};
  std::vector<float> in1 = {2, -1};
  const int out_shape = 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {2, 0};

  ASSERT_EQ(ElementDivRelu6(in0.data(), in1.data(), output.data(), out_shape), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDiv_01) {
  std::vector<float> in0 = {8};
  std::vector<float> in1 = {1, -4};
  const int out_shape = 1 * 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {8, -2};
  bool first_scalar = true;

  ASSERT_EQ(ElementOptDiv(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDiv_02) {
  std::vector<float> in0 = {6, -2};
  std::vector<float> in1 = {-1};
  const int out_shape = 1 * 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {-6, 2};
  bool first_scalar = false;

  ASSERT_EQ(ElementOptDiv(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDivRelu_01) {
  std::vector<float> in0 = {8};
  std::vector<float> in1 = {1, -4};
  const int out_shape = 1 * 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {8, 0};
  bool first_scalar = true;

  ASSERT_EQ(ElementOptDivRelu(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDivRelu_02) {
  std::vector<float> in0 = {18, -2};
  std::vector<float> in1 = {-2};
  const int out_shape = 1 * 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {0, 1};
  bool first_scalar = false;

  ASSERT_EQ(ElementOptDivRelu(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDivRelu6_01) {
  std::vector<float> in0 = {18};
  std::vector<float> in1 = {2, -1};
  const int out_shape = 1 * 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {6, 0};
  bool first_scalar = true;

  ASSERT_EQ(ElementOptDivRelu6(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDivRelu6_02) {
  std::vector<float> in0 = {18, -4};
  std::vector<float> in1 = {2};
  const int out_shape = 1 * 2;
  std::vector<float> output;
  output.resize(out_shape, 0.0f);
  std::vector<float> benchmark = {6, 0};
  bool first_scalar = false;

  ASSERT_EQ(ElementOptDivRelu6(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDivInt_01) {
  std::vector<int> in0 = {12};
  std::vector<int> in1 = {4, 3};
  const int out_shape = 1 * 2;
  std::vector<int> output;
  output.resize(out_shape, 0);
  std::vector<int> benchmark = {3, 4};
  bool first_scalar = true;

  ASSERT_EQ(ElementOptDivInt(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

TEST_F(HiSparkDivFp32Test, ElementOptDivInt_02) {
  std::vector<int> in0 = {18, 16};
  std::vector<int> in1 = {2};
  const int out_shape = 1 * 2;
  std::vector<int> output;
  output.resize(out_shape, 0);
  std::vector<int> benchmark = {9, 8};
  bool first_scalar = false;

  ASSERT_EQ(ElementOptDivInt(in0.data(), in1.data(), output.data(), out_shape, first_scalar), NNACL_OK);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
