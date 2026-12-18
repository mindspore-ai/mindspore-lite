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
#include <cmath>
#include <vector>
#include "nnacl_c/int8/sub_int8.h"
#include "nnacl_c/int8/quantize.h"
#include "nnacl_c/int8/arithmetic_int8.h"
#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSubInt8Test : public ::testing::Test {
 public:
  HiSparkSubInt8Test() {}
};

// 2D_01:Same shape
TEST_F(HiSparkSubInt8Test, ElementSubInt8_2D_01) {
  std::vector<int8_t> input1 = {-24, 5, -72, -32, 109, -38};
  std::vector<int8_t> input2 = {-74, -77, -77, -83, -69, -82};
  std::vector<int8_t> benchmark = {50, 82, 5, 51, 127, 44};
  std::vector<int8_t> output(benchmark.size());
  const SubQuantArg param = {{1, 0}, {1, 0}, {1, 0},  -128,    127, 1073741824, 1073741824, 1073741824, 0,
                             0,      18,     1048576, 1048576, 0,   0,          0,          18};
  SubInt8(input1.data(), input2.data(), output.data(), 6, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
// 2D_02:Broadcasting
TEST_F(HiSparkSubInt8Test, ElementSubInt8_2D_02) {
  std::vector<int8_t> input1 = {64, 33, 70, 9, 21, 35};
  std::vector<int8_t> input2 = {-16, 20, -53};
  std::vector<int8_t> benchmark = {80, 13, 123, 25, 1, 88};
  std::vector<int8_t> output(benchmark.size());
  const SubQuantArg param = {{1, 0}, {1, 0}, {1, 0},  -128,    127, 1073741824, 1073741824, 1073741824, 0,
                             0,      18,     1048576, 1048576, 0,   0,          0,          18};
  std::vector<int8_t> tile1(benchmark.size());
  std::vector<int8_t> tile2(benchmark.size());
  ArithmeticParameter tile_para = {{"", 0, 1, 0}, true, 2, 0, {2, 3}, 6, {1, 3}, 3, {2, 3}, 6};
  TileDimensionsInt8(input1.data(), input2.data(), tile1.data(), tile2.data(), &tile_para);
  SubInt8(tile1.data(), tile2.data(), output.data(), 6, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
// 2D_03:Constant folding
TEST_F(HiSparkSubInt8Test, ElementSubInt8_2D_03) {
  std::vector<int8_t> input1 = {70, 82, 30, 64, 61, 27};
  std::vector<int8_t> m0_weight0 = {-1};
  std::vector<int8_t> benchmark = {71, 83, 31, 65, 62, 28};
  std::vector<int8_t> output(benchmark.size());
  const SubQuantArg param = {{1, 0}, {1, 0}, {1, 0},  -128,    127, 1073741824, 1073741824, 1073741824, 0,
                             0,      18,     1048576, 1048576, 0,   0,          0,          18};
  std::vector<int8_t> tile1(benchmark.size());
  std::vector<int8_t> tile2(benchmark.size());
  ArithmeticParameter tile_para = {{"", 0, 1, 0}, true, 2, 0, {2, 3}, 6, {1, 1}, 1, {2, 3}, 6};
  TileDimensionsInt8(input1.data(), m0_weight0.data(), tile1.data(), tile2.data(), &tile_para);
  SubInt8(tile1.data(), tile2.data(), output.data(), 6, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
// 3D_04:Same shape
TEST_F(HiSparkSubInt8Test, ElementSubInt8_3D_04) {
  std::vector<int8_t> input1 = {13, -48, -37, -53, -75, -77, -84, -37, -7, -21, -56, -54, -75, -64, -15, 58, 4, -83};
  std::vector<int8_t> input2 = {-83, -41, 98, -90, -93, -60, -85, -69, -64, -56, -42, -85, 15, -75, -40, -83, -76, -36};
  std::vector<int8_t> benchmark = {96, -7, -128, 37, 18, -17, 1, 32, 57, 35, -14, 31, -90, 11, 25, 127, 80, -47};
  std::vector<int8_t> output(benchmark.size());
  const SubQuantArg param = {{1, 0}, {1, 0}, {1, 0},  -128,    127, 1073741824, 1073741824, 1073741824, 0,
                             0,      18,     1048576, 1048576, 0,   0,          0,          18};
  SubInt8(input1.data(), input2.data(), output.data(), 18, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
// 3D_05:Broadcasting
TEST_F(HiSparkSubInt8Test, ElementSubInt8_3D_05) {
  std::vector<int8_t> input1 = {87, 69, 94, 68, 87, 67, 90, 85, 69, 71, 61, 94, 76, 87, 95, 81, 75, 79};
  std::vector<int8_t> input2 = {53, -122, -122, -34, -122, -122, -122, 9, -78};
  std::vector<int8_t> benchmark = {34, 127, 127, 102, 127, 127, 127, 76, 127,
                                   18, 127, 127, 110, 127, 127, 127, 66, 127};
  std::vector<int8_t> output(benchmark.size());
  const SubQuantArg param = {{1, 0}, {1, 0}, {1, 0},  -128,    127, 1073741824, 1073741824, 1073741824, 0,
                             0,      18,     1048576, 1048576, 0,   0,          0,          18};
  std::vector<int8_t> tile1(benchmark.size());
  std::vector<int8_t> tile2(benchmark.size());
  ArithmeticParameter tile_para = {{"", 0, 1, 0}, true, 3, 0, {2, 3, 3}, 18, {1, 3, 3}, 9, {2, 3, 3}, 18};
  TileDimensionsInt8(input1.data(), input2.data(), tile1.data(), tile2.data(), &tile_para);
  SubInt8(tile1.data(), tile2.data(), output.data(), 18, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
// 3D_06:Constant folding
TEST_F(HiSparkSubInt8Test, ElementSubInt8_3D_06) {
  std::vector<int8_t> input1 = {0, 14, 4, -11, 0, 12, -5, 4, 0, -6, 1, -10, -5, 3, 6, 1, -1, 14};
  std::vector<int8_t> m0_weight0 = {-5};
  std::vector<int8_t> benchmark = {5, 19, 9, -6, 5, 17, 0, 9, 5, -1, 6, -5, 0, 8, 11, 6, 4, 19};
  std::vector<int8_t> output(benchmark.size());
  const SubQuantArg param = {{1, 0}, {1, 0}, {1, 0},  -128,    127, 1073741824, 1073741824, 1073741824, 0,
                             0,      18,     1048576, 1048576, 0,   0,          0,          18};
  std::vector<int8_t> tile1(benchmark.size());
  std::vector<int8_t> tile2(benchmark.size());
  ArithmeticParameter tile_para = {{"", 0, 1, 0}, true, 3, 0, {2, 3, 3}, 18, {1, 1, 1}, 1, {2, 3, 3}, 18};
  TileDimensionsInt8(input1.data(), m0_weight0.data(), tile1.data(), tile2.data(), &tile_para);
  SubInt8(tile1.data(), tile2.data(), output.data(), 18, &param);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
// 4D_07:Broadcasting
TEST_F(HiSparkSubInt8Test, ElementSubInt8_4D_07) {
  std::vector<int8_t> input0 = {-128, 60, -42, -41, -82, -55, -77, -1};
  std::vector<int8_t> input1 = {74, 41, 127, -7, 25, 80, 24, 102};
  const int out_shape = 1 * 2 * 4 * 4;
  std::vector<int8_t> output;
  output.resize(out_shape, 0);
  std::vector<int8_t> tile_input1;
  tile_input1.resize(out_shape, 0);
  std::vector<int8_t> tile_input2;
  tile_input2.resize(out_shape, 0);

  std::vector<int8_t> benchmark = {
    -86, -60, -128, -22, 63, 89,  21, 127, -18, 8,   -60, 46,  -17, 9,  -59, 47,
    -11, -54, -10,  -72, 11, -33, 11, -50, -7,  -50, -6,  -68, 53,  10, 54,  -8,
  };
  const SubQuantArg quant = {{0.000186498, 64},
                             {0.000186498, 64},
                             {0.000235443, 74},
                             -128,
                             127,
                             1073741824,
                             1073741824,
                             1701059113,
                             0,
                             0,
                             19,
                             1048576,
                             1048576,
                             0,
                             0,
                             0,
                             19};
  ArithmeticParameter tile_para = {
    {"", 0, 1, 0}, false, 4, 0, {1, 2, 4, 1}, 0, {1, 2, 1, 4}, 0, {1, 2, 4, 4}, 0, {}, {}, {}, {}, {}};
  TileDimensionsInt8(input0.data(), input1.data(), tile_input1.data(), tile_input2.data(), &tile_para);
  SubInt8(tile_input1.data(), tile_input2.data(), output.data(), 32, &quant);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
