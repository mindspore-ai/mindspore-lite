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
#include <vector>
#include <cmath>
#include "nnacl_c/mul_parameter.h"
#include "nnacl_c/int8/mul_int8.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "nnacl_c/int8/arithmetic_int8.h"

#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkMulInt8Test : public ::testing::Test {
 public:
  HiSparkMulInt8Test() {}
};

TEST_F(HiSparkMulInt8Test, Mul) {
  std::vector<int8_t> input0 = {-19, -55, 127, -128};
  std::vector<int8_t> input1 = {-128, 127, -19, -55};
  std::vector<int8_t> benchmark = {-128, 4, 70, -128};
  int64_t real_dst_count = 4;
  const MulQuantArg quant_arg = {
    {0.0274509806, 128}, {0.0274509806, 128}, {0.105882354, -128}, 1956284316, -128, 127, 0, 7};
  const int length = input0.size();
  std::vector<int8_t> output(length);
  Mul(input0.data(), input1.data(), output.data(), real_dst_count, &quant_arg);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_TRUE(equality);
}

TEST_F(HiSparkMulInt8Test, FastMul) {
  std::vector<int8_t> input0 = {-54, -50, 44, 29};
  std::vector<int8_t> input1 = {-24, 97,  -47, -112, 7, 19,  -32, -8, -53, -128, -60, -9,
                                -78, -20, 58,  31,   8, -17, 127, 52, -67, 33,   -73, 30};
  std::vector<int8_t> benchmark = {-18, -128, 5,    61,  -49, -58, -10,  -34, 11, 75,  18, -33,
                                   36,  -23,  -100, -69, -50, -26, -128, -88, 25, -71, 31, -68};
  int depth = 2;
  int64_t real_dst_count = 12;
  bool input1_broad = false;
  std::vector<int8_t> output;
  output.resize(depth * real_dst_count, 0);
  MulQuantArg quant_arg = {{0.0177217443, 9}, {0.0177217443, 9}, {0.0141733726, -33}, 1522718336, -128, 127, 0, 5};
  FastMulNHWC(input0.data(), input1.data(), output.data(), depth, real_dst_count, input1_broad, &quant_arg);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_TRUE(equality);
}

// input1:1*2*4*1 ,input2:1*2*1*4
TEST_F(HiSparkMulInt8Test, Broadcasting) {
  std::vector<int8_t> input0 = {-13, -111, -5, -21, -111, -128, -81, 33};
  std::vector<int8_t> input1 = {104, 83, 97, 35, 127, 90, 108, 70};
  const int out_shape = 1 * 2 * 4 * 4;
  std::vector<int8_t> output;
  output.resize(out_shape, 0);

  std::vector<int8_t> tile_input1;
  tile_input1.resize(out_shape, 0);
  std::vector<int8_t> tile_input2;
  tile_input2.resize(out_shape, 0);
  std::vector<int8_t> input0_shape = {1, 2, 4, 1};
  std::vector<int8_t> input1_shape = {1, 2, 1, 4};
  std::vector<int8_t> benchmark = {42,   31,  38,  5,   -96,  -92,  -95,  -83,  53,  41,  49,  12,  31,  21, 27,  -3,
                                   -101, -94, -97, -90, -127, -116, -121, -110, -53, -54, -54, -55, 127, 94, 110, 77};

  const MulQuantArg quant = {{0.01488248724490404129, 86},
                             {0.01488248724490404129, 86},
                             {0.02984090149402618408, -61},
                             2040229084,
                             -128,
                             127,
                             0,
                             7};
  ArithmeticParameter tile_para = {};
  tile_para.broadcasting_ = true;
  tile_para.ndim_ = 4;
  tile_para.in_elements_num0_ = input0.size();
  tile_para.in_elements_num1_ = input1.size();
  tile_para.out_elements_num_ = out_shape;
  for (size_t i = 0; i < tile_para.ndim_; ++i) {
    tile_para.in_shape0_[i] = input0_shape[i];
    tile_para.in_shape1_[i] = input1_shape[i];
    tile_para.out_shape_[i] = std::max(input0_shape[i], input1_shape[i]);
  }
  TileDimensionsInt8(input0.data(), input1.data(), tile_input1.data(), tile_input2.data(), &tile_para);
  Mul(tile_input1.data(), tile_input2.data(), output.data(), 32, &quant);
  const bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_TRUE(equality);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
