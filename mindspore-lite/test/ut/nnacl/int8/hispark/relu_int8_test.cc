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
#include "nnacl_c/int8/relux_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReluInt8Test : public ::testing::Test {
 public:
  HiSparkReluInt8Test() {}
};

TEST_F(HiSparkReluInt8Test, InputScalar) {
  size_t length = 1;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {110};
  benchmark = {110};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.07843f, 0},  // input_arg: scale, zp=0
    {0.07843f, 0},  // output_arg: scale, zp=128
    1073741824,     // input_multiplier = 2^11
    1,              // left_shift = 1
    0,              // right_shift = 0
    -128,           // quantized_output_min = -128
    127             // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, InputVector) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {0, -5, 10, -15};
  benchmark = {0, 0, 10, 0};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.07843f, 0},  // input_arg: scale, zp=0
    {0.07843f, 0},  // output_arg: scale, zp=128
    1073741824,     // input_multiplier = 2^11
    1,              // left_shift = 1
    0,              // right_shift = 0
    -128,           // quantized_output_min = -128
    127             // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, InputInt8Max) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {INT8_MAX, INT8_MAX, INT8_MAX, INT8_MAX};
  benchmark = {INT8_MAX, INT8_MAX, INT8_MAX, INT8_MAX};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.07843f, 0},  // input_arg: scale, zp=0
    {0.07843f, 0},  // output_arg: scale, zp=128
    1073741824,     // input_multiplier = 2^11
    1,              // left_shift = 1
    0,              // right_shift = 0
    -128,           // quantized_output_min = -128
    127             // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, InputInt8Min) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {INT8_MAX, INT8_MAX, INT8_MAX, INT8_MAX};
  benchmark = {INT8_MAX, INT8_MAX, INT8_MAX, INT8_MAX};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.07843f, 0},  // input_arg: scale, zp=0
    {0.07843f, 0},  // output_arg: scale, zp=128
    1073741824,     // input_multiplier = 2^11
    1,              // left_shift = 1
    0,              // right_shift = 0
    -128,           // quantized_output_min = -128
    127             // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, scale0) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {0, -5, 10, -15};
  benchmark = {0, 0, 10, 0};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.0f, 0},   // input_arg: scale, zp=0
    {0.0f, 0},   // output_arg: scale, zp=128
    1073741824,  // input_multiplier = 2^11
    1,           // left_shift = 1
    0,           // right_shift = 0
    -128,        // quantized_output_min = -128
    127          // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, ScaleMinus1) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {0, -5, 10, -15};
  benchmark = {0, 0, 10, 0};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {-0.1f, 0},  // input_arg: scale, zp=0
    {-0.1f, 0},  // output_arg: scale, zp=128
    1073741824,  // input_multiplier = 2^11
    1,           // left_shift = 1
    0,           // right_shift = 0
    -128,        // quantized_output_min = -128
    127          // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, ZpMinus128) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {0, -5, 10, -15};
  benchmark = {0, -4, 10, -14};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.07843f, -128},  // input_arg: scale, zp=0
    {0.07843f, -128},  // output_arg: scale, zp=128
    1073741824,        // input_multiplier = 2^11
    1,                 // left_shift = 1
    0,                 // right_shift = 0
    -128,              // quantized_output_min = -128
    127                // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluInt8Test, Zp127) {
  size_t length = 4;
  // aollcate src/dst
  std::vector<int8_t> src(length);
  std::vector<int8_t> dst(length);
  std::vector<int8_t> benchmark(length);
  // set value of src and benchmark
  src = {0, -5, 10, -15};
  benchmark = {127, 127, 127, 127};

  // set relu_int8 quantconfig
  ReluXQuantArg arg = {
    {0.07843f, 127},  // input_arg: scale, zp=0
    {0.07843f, 127},  // output_arg: scale, zp=128
    1073741824,       // input_multiplier = 2^11
    1,                // left_shift = 1
    0,                // right_shift = 0
    -128,             // quantized_output_min = -128
    127               // quantized_output_max = 127
  };

  // relu_int8 function
  ReluXInt8(src.data(), length, dst.data(), &arg);
  bool equality = compare_arrays(dst.data(), benchmark.data(), length, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
