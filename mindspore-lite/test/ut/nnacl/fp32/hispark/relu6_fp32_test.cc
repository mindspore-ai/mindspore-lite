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
class HiSparkRelu6Fp32Test : public ::testing::Test {
 public:
  HiSparkRelu6Fp32Test() {}
};

TEST_F(HiSparkRelu6Fp32Test, Relu6Fp32_01) {
  std::vector<float> input = {-4.160101, 5.701378, 2.456083, 4.319327, 6.995221,  8.555650,
                              -2.641404, 4.877877, 4.069171, 5.470183, -2.469176, 7.015748};
  std::vector<float> benchmark = {0.000000, 5.701378, 2.456083, 4.319327, 6.000000, 6.000000,
                                  0.000000, 4.877877, 4.069171, 5.470183, 0.000000, 6.000000};
  std::vector<float> output(benchmark.size());
  Fp32Relu6(input.data(), input.size(), output.data());
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkRelu6Fp32Test, Relu6Fp32_02) {
  std::vector<float> input = {-4.160101, 5.701378, 2.456080,  4.319327,  6.995221, 8.555650, -2.641404, 4.877877,
                              4.069171,  5.470183, -2.469176, 7.015748,  8.435822, 4.456640, -3.068037, 4.063459,
                              -1.012523, 6.000362, 7.178910,  -2.081212, 6.449270, 6.666001, 3.787391,  3.789418};
  std::vector<float> benchmark = {0.000000, 5.701378, 2.456080, 4.319327, 6.000000, 6.000000, 0.000000, 4.877877,
                                  4.069171, 5.470183, 0.000000, 6.000000, 6.000000, 4.456640, 0.000000, 4.063459,
                                  0.000000, 6.000000, 6.000000, 0.000000, 6.000000, 6.000000, 3.787391, 3.789418};
  std::vector<float> output(benchmark.size());
  Fp32Relu6(input.data(), input.size(), output.data());
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
