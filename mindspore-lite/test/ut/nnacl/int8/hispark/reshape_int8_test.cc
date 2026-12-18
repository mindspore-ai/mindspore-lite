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
#include "nnacl_c/int8/reshape_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReshapeInt8Test : public ::testing::Test {
 public:
  HiSparkReshapeInt8Test() {}
};

TEST_F(HiSparkReshapeInt8Test, InputScalar) {
  const int64_t length = 1;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {15};
  benchmark = {15};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, -128},  // input quant config
    {0.0006641512736678123474, -128},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, InputVector) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {16, 25, 123, 19};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, -128},  // input quant config
    {0.0006641512736678123474, -128},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, InputINT8Max) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {INT8_MAX, INT8_MAX, INT8_MAX, INT8_MAX};
  benchmark = {INT8_MAX, INT8_MAX, INT8_MAX, INT8_MAX};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, -128},  // input quant config
    {0.0006641512736678123474, -128},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, InputINT8Min) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {INT8_MIN, INT8_MIN, INT8_MIN, INT8_MIN};
  benchmark = {INT8_MIN, INT8_MIN, INT8_MIN, INT8_MIN};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, -128},  // input quant config
    {0.0006641512736678123474, -128},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, Scale0) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {16, 25, 123, 19};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0f, -128},  // input quant config
    {0.0f, -128},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, ScaleMinus1) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {16, 25, 123, 19};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {-0.1f, -128},  // input quant config
    {-0.1f, -128},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, Zp0) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {16, 25, 123, 19};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, 0},  // input quant config
    {0.0006641512736678123474, 0},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, Zp127) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {16, 25, 123, 19};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, 127},  // input quant config
    {0.0006641512736678123474, 127},  // output quant config
    -128,
    127  // minimum , maximum
  };
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, ScaleNE) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {-128, -128, -128, -128};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {{0.0f, -128}, {0.0006641512736678123474, -128}, -128, 127};
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, ZpNE) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 19};
  benchmark = {127, 127, 127, 127};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {
    {0.0006641512736678123474, -128}, {0.0006641512736678123474, 0}, -128, 127};
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReshapeInt8Test, ScaleZpNE) {
  const int64_t length = 4;
  std::vector<int8_t> input_data(length);
  std::vector<int8_t> output_data(length);
  std::vector<int8_t> benchmark(length);
  input_data = {16, 25, 123, 87};
  benchmark = {20, 20, 20, 20};

  // set reshapeint8 config
  const ReshapeQuantArg reshape_quant_arg = {{0.0f, 0}, {0.0006641512736678123474, 10}, 20, 100};
  // reshapeint8 function
  Int8Reshape(input_data.data(), output_data.data(), length, reshape_quant_arg);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_data.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
