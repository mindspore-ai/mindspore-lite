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
#include "nnacl_c/fp32/activation_fp32.h"

#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkLeakyReluFp32Test : public ::testing::Test {
 public:
  HiSparkLeakyReluFp32Test() {}
};

TEST_F(HiSparkLeakyReluFp32Test, LeakyReluFp32_01) {
  std::vector<float> input = {0.534296, -4.681432, -0.306970, 4.246228, -1.024081, 1.249225,
                              2.798187, 2.839253,  0.192801,  3.579520, -1.086219, 3.886932};
  std::vector<float> benchmark = {0.534296, -0.046814, -0.003070, 4.246228, -0.010241, 1.249225,
                                  2.798187, 2.839253,  0.192801,  3.579520, -0.010862, 3.886932};
  std::vector<float> output(benchmark.size());
  LRelu(input.data(), input.size(), output.data(), 0.01f);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkLeakyReluFp32Test, LeakyReluFp32_02) {
  std::vector<float> input = {-2.597728, -2.197836, -4.468794, 2.955818,  -0.829448, -2.708834, -2.682097, 4.013999,
                              3.339166,  0.535309,  1.161108,  -0.256744, -1.083335, 4.154769,  -3.743873, -0.815532,
                              -1.554381, -0.018493, -0.423681, 0.188895,  -3.600810, 0.131415,  -2.575812, -3.156687};
  std::vector<float> benchmark = {-0.025977, -0.021978, -0.044688, 2.955818,  -0.008294, -0.027088,
                                  -0.026821, 4.013999,  3.339166,  0.535309,  1.161108,  -0.002567,
                                  -0.010833, 4.154769,  -0.037439, -0.008155, -0.015544, -0.000185,
                                  -0.004237, 0.188895,  -0.036008, 0.131415,  -0.025758, -0.031567};
  std::vector<float> output(benchmark.size());
  LRelu(input.data(), input.size(), output.data(), 0.01f);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkLeakyReluFp32Test, LeakyReluFp32_03) {
  std::vector<float> input = {-4.351658, 2.626526,  -0.725581, 1.266437, 2.275934,  1.793167,
                              -0.294993, -1.121015, -1.240401, 1.400488, -0.052056, 3.491323};
  std::vector<float> benchmark = {-0.435166, 2.626526,  -0.072558, 1.266437, 2.275934,  1.793167,
                                  -0.029499, -0.112102, -0.124040, 1.400488, -0.005206, 3.491323};
  std::vector<float> output(benchmark.size());
  LRelu(input.data(), input.size(), output.data(), 0.1f);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkLeakyReluFp32Test, LeakyReluFp32_04) {
  std::vector<float> input = {-1.687862, -3.813443, 0.703873, 4.063542, 2.840618,  1.225159,  -1.849435, 0.418802,
                              -4.087552, 1.789454,  2.250960, 4.650316, 1.789454,  2.250960,  4.650316,  -2.396026,
                              -4.815436, 0.456085,  2.067905, 2.904075, -3.062611, -2.382471, 0.125909,  -1.693992};
  std::vector<float> benchmark = {-0.168786, -0.381344, 0.703873, 4.063542, 2.840618,  1.225159,  -0.184944, 0.418802,
                                  -0.408755, 1.789454,  2.250960, 4.650316, 1.789454,  2.250960,  4.650316,  -0.239603,
                                  -0.481544, 0.456085,  2.067905, 2.904075, -0.306261, -0.238247, 0.125909,  -0.169399};
  std::vector<float> output(benchmark.size());
  LRelu(input.data(), input.size(), output.data(), 0.1f);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
