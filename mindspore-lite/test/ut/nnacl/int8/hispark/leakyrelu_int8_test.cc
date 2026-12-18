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
#include <vector>
#include <cmath>
#include "nnacl_c/int8/leaky_relu_int8.h"
#include "nnacl_c/errorcode.h"

#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkLeakyReluInt8Test : public ::testing::Test {
 public:
  HiSparkLeakyReluInt8Test() {}
};

TEST(HiSparkLeakyReluInt8CompatibilityTest, InferenceAndQasUseTheirRespectiveZeroPoints) {
  const LeakyReluQuantArg param = {{0.25f, -8}, {0.125f, 3}, 0.25f, 1, 4, 1};
  const int8_t input[] = {-12, -8, -4, 4};
  const int8_t inference[] = {13, 15, 17, 27};
  const int8_t qas[] = {1, 3, 11, 27};
  int8_t output[4] = {};
  ASSERT_EQ(DoLeakReluInt8(input, output, &param, 0), NNACL_OK);
  for (int i = 0; i < param.element_num; ++i) {
    EXPECT_EQ(output[i], inference[i]);
  }
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(input, output, &param, 0), NNACL_OK);
  for (int i = 0; i < param.element_num; ++i) {
    EXPECT_EQ(output[i], qas[i]);
  }
}

TEST_F(HiSparkLeakyReluInt8Test, LeakyReluInt8_01) {
  std::vector<int8_t> input = {0, -5, 10, -15};
  std::vector<int8_t> benchmark = {0, -1, 10, -2};
  std::vector<int8_t> output(benchmark.size());
  const LeakyReluQuantArg leakyrelu_param = {{1, 0}, {1, 0}, 0.1, 1, 4, 1};
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(input.data(), output.data(), &leakyrelu_param, 0), NNACL_OK);
  ASSERT_EQ(output, benchmark);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkLeakyReluInt8Test, LeakyReluInt8_02) {
  std::vector<int8_t> input = {0, -5, 10, -15};
  std::vector<int8_t> benchmark = {0, -5, 10, -15};
  std::vector<int8_t> output(benchmark.size());
  const LeakyReluQuantArg leakyrelu_param = {{1, -128}, {1, -128}, 0.1, 1, 4, 1};
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(input.data(), output.data(), &leakyrelu_param, 0), NNACL_OK);
  ASSERT_EQ(output, benchmark);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkLeakyReluInt8Test, LeakyReluInt8_03) {
  std::vector<int8_t> input = {0, -5, 10, -15};
  std::vector<int8_t> benchmark = {114, 114, 115, 113};
  std::vector<int8_t> output(benchmark.size());
  const LeakyReluQuantArg leakyrelu_param = {{1, 127}, {1, 127}, 0.1, 1, 4, 1};
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(input.data(), output.data(), &leakyrelu_param, 0), NNACL_OK);
  ASSERT_EQ(output, benchmark);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkLeakyReluInt8Test, LeakyReluInt8_04) {
  std::vector<int8_t> input = {0, -5, 10, -60};
  std::vector<int8_t> benchmark = {0, 0, 10, -1};
  std::vector<int8_t> output(benchmark.size());
  const LeakyReluQuantArg leakyrelu_param = {{1, 0}, {1, 0}, 0.01, 1, 4, 1};
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(input.data(), output.data(), &leakyrelu_param, 0), NNACL_OK);
  ASSERT_EQ(output, benchmark);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
