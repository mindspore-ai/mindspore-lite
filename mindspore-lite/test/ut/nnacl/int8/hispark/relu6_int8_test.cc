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
#include "nnacl_c/int8/relux_int8.h"

#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkRelu6Int8Test : public ::testing::Test {
 public:
  HiSparkRelu6Int8Test() {}
};

TEST_F(HiSparkRelu6Int8Test, Relu6Int8_01) {
  std::vector<int8_t> input = {0, -5, 10, -15};
  std::vector<int8_t> benchmark = {0, 0, 6, 0};
  std::vector<int8_t> output(benchmark.size());
  const ReluXQuantArg relu6_param = {{1, 0}, {1, 0}, 1073741824, 1, 0, -128, 6};
  ReluXInt8(input.data(), input.size(), output.data(), &relu6_param);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkRelu6Int8Test, Relu6Int8_02) {
  std::vector<int8_t> input = {0, -5, 10, -15};
  std::vector<int8_t> benchmark = {127, 127, 127, 127};
  std::vector<int8_t> output(benchmark.size());
  const ReluXQuantArg relu6_param = {{1, 127}, {1, 127}, 1073741824, 1, 0, -128, 133};
  ReluXInt8(input.data(), input.size(), output.data(), &relu6_param);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkRelu6Int8Test, Relu6Int8_03) {
  std::vector<int8_t> input = {0, -5, 10, -126};
  std::vector<int8_t> benchmark = {-122, -122, -122, -126};
  std::vector<int8_t> output(benchmark.size());
  const ReluXQuantArg relu6_param = {{1, -128}, {1, -128}, 1073741824, 1, 0, -128, -122};
  ReluXInt8(input.data(), input.size(), output.data(), &relu6_param);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.9999);
  ASSERT_TRUE(equality);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
