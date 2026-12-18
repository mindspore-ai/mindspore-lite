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
#include <iostream>
#include <cmath>
#include "nnacl_c/int8/quantize.h"
#include "nnacl_c/int8/div_int8.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "nnacl_c/int8/arithmetic_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkDivInt8Test : public ::testing::Test {
 public:
  HiSparkDivInt8Test() {}
};

// input2x3_weight2x3
TEST_F(HiSparkDivInt8Test, DivInt8) {
  std::vector<int8_t> input0 = {-39, -73, -31, 127, -66, 95};
  std::vector<int8_t> input1 = {127, -7, -98, 11, 38, 40};
  std::vector<int8_t> benchmark = {-100, -92, 127, 17, -98, -23};
  int64_t real_dst_count = 6;
  const DivQuantArg param = {{0.0033733, 128}, {0.00319717, 128}, {0.0133352, -128}, -128, 127, 1327421568, 7};
  const int length = input0.size();
  std::vector<int8_t> output(length);
  DivInt8(input0.data(), input1.data(), output.data(), real_dst_count, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// all zero
TEST_F(HiSparkDivInt8Test, DivInt8AllZero) {
  std::vector<int8_t> input0 = {-39, -73, -31, 127, -66, 95};
  std::vector<int8_t> input1 = {-128, -128, -128, -128, -128, -128};
  int64_t real_dst_count = 6;
  const DivQuantArg param = {{0.0033733, 128}, {0.00319717, 128}, {0.0133352, -128}, -128, 127, 1327421568, 7};
  const int length = input0.size();
  std::vector<int8_t> output(length);
  int ret = DivInt8(input0.data(), input1.data(), output.data(), real_dst_count, &param);
  ASSERT_NE(ret, 0);
}

TEST_F(HiSparkDivInt8Test, DivScalarInt8) {
  std::vector<int8_t> in0 = {-1, -1, -1, -1, -1, -1};
  std::vector<int8_t> in1 = {1};
  std::vector<int8_t> benchmark = {-50, -50, -50, -50, -50, -50};
  int64_t real_dst_count = 6;
  std::vector<int8_t> output;
  output.resize(real_dst_count, 0);
  const DivQuantArg param = {{0.0033733, 128}, {0.00319717, 128}, {0.0133352, -128}, -128, 127, 1327421568, 7};
  DivScalarInt8(in0.data(), in1.data(), output.data(), real_dst_count, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input1:1*2*4*1 ,input2:1*2*1*4
TEST_F(HiSparkDivInt8Test, Broadcasting) {
  std::vector<int8_t> input0 = {-88, 35, -116, -10, -62, -40, 29, -128};
  std::vector<int8_t> input1 = {-68, -26, -2, 93, 52, 38, 127, 5};
  const int out_shape = 1 * 2 * 4 * 4;
  std::vector<int8_t> output;
  output.resize(out_shape, 0);

  std::vector<int8_t> tile_input1;
  tile_input1.resize(out_shape, 0);
  std::vector<int8_t> tile_input2;
  tile_input2.resize(out_shape, 0);

  std::vector<int8_t> benchmark = {82, 20, 25, 29, -128, 72, 55, 41, 127, 9,  18, 27, -57, 53, 44, 37,
                                   32, 32, 32, 32, 35,   35, 34, 36, 43,  45, 39, 51, 23,  22, 27, 17};
  const DivQuantArg quant = {{0.0208667, 60}, {0.0208667, 60}, {0.0705703, 32}, -128, 127, 1901900160, 4};
  ArithmeticParameter tile_para = {
    {"", 0, 1, 0}, true, 4, 0, {1, 2, 4, 1}, 0, {1, 2, 1, 4}, 0, {1, 2, 4, 4}, 0, {}, {}, {}, {}, {}};

  TileDimensionsInt8(input0.data(), input1.data(), tile_input1.data(), tile_input2.data(), &tile_para);

  DivInt8(tile_input1.data(), tile_input2.data(), output.data(), 32, &quant);

  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
