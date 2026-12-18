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
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>
#include "nnacl_c/int8/add_int8.h"
#include "nnacl_c/errorcode.h"
#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkAddInt8Test : public ::testing::Test {};

TEST_F(HiSparkAddInt8Test, Add2DInt8_Scalar_01) {
  std::vector<int8_t> input1 = {87, 11, 94, -59, -14, 93};
  std::vector<int8_t> input2 = {107, -127, 125, 19, 42, -13};
  std::vector<int8_t> benchmark = {127, -116, 127, -40, 28, 80};
  std::vector<int8_t> output(benchmark.size());
  {
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddInt8(input1.data(), input2.data(), output.data(), output.size(), &para);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add2DInt8_Scalar_02) {
  std::vector<int8_t> input1 = {2};
  std::vector<int8_t> input2 = {2};
  std::vector<int8_t> benchmark = {4};
  std::vector<int8_t> output(benchmark.size());
  {
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddOptInt8(input2.data(), input1.front(), output.data(), output.size(), &para, &para.in1_args_, &para.in0_args_);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add2DInt8_Scalar_06) {
  std::vector<int8_t> input1 = {103, 54, -42, 108, 19, -33};

  std::vector<int8_t> benchmark = {108, 64, -27, 118, 34, -13};
  std::vector<int8_t> output(benchmark.size());
  {
    const int8_t m0_weight0[] = {
      5, 10, 15, 10, 15, 20,
    };
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddInt8(input1.data(), m0_weight0, output.data(), output.size(), &para);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add3D_Scalar_01) {
  std::vector<int8_t> input1 = {104, -62, -29, 81, 44,   -2,  -124, 116,  77,  64,  -19, 28,
                                120, -1,  -51, 31, -108, 118, 7,    -108, -23, -30, 1,   -92};
  std::vector<int8_t> input2 = {-26, 31, 90,  -7,  -60, -54, 100, 125, -102, -84, 26,  116,
                                93,  96, 124, 113, 63,  3,   -45, -30, -106, -13, -97, -20};
  std::vector<int8_t> benchmark = {78,  -31, 61, 74,  -16, -56, -24, 127,  -25,  -20, 7,   127,
                                   127, 95,  73, 127, -45, 121, -38, -128, -128, -43, -96, -112};
  std::vector<int8_t> output(benchmark.size());
  {
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddInt8(input1.data(), input2.data(), output.data(), output.size(), &para);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add3D_Scalar_02) {
  std::vector<int8_t> input1 = {91, 56, -42, 88, -125, 24, 66, -107};

  std::vector<int8_t> benchmark = {96, 66, -32, 103, -115, 39, 81, -87};
  std::vector<int8_t> output(benchmark.size());
  {
    const int8_t m0_weight0[] = {5, 10, 10, 15, 10, 15, 15, 20};
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddInt8(input1.data(), m0_weight0, output.data(), output.size(), &para);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add4D_Scalar_01) {
  std::vector<int8_t> input1 = {-22, -106, 19, 3, -6, -122, 75, -47, 29, 11, 92, -72, 66, 91, -4, -103};
  std::vector<int8_t> input2 = {-72, -90, 14, -80, 2, -56, -113, -61, -69, -97, 3, -97, -7, -71, -122, -91};
  std::vector<int8_t> benchmark = {-94, -128, 33, -77, -4, -128, -38, -108, -40, -86, 95, -128, 59, 20, -126, -128};
  std::vector<int8_t> output(benchmark.size());
  {
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddInt8(input1.data(), input2.data(), output.data(), output.size(), &para);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add4D_Scalar_02) {
  std::vector<int8_t> input1 = {20, 79, -32, 40, 0, -55, 60, -21, -56, 70, 28, -15, 38, -90, 59, -10};

  std::vector<int8_t> benchmark = {25, 89, -22, 55, 10, -40, 75, -1, -51, 80, 38, 0, 48, -75, 74, 10};
  std::vector<int8_t> output(benchmark.size());
  {
    const int8_t m0_weight0[] = {5, 10, 10, 15, 10, 15, 15, 20, 5, 10, 10, 15, 10, 15, 15, 20};
    AddQuantParameter para = {20, -128, 127, {0, 0, 0, 1073741824}, {0, 0, 0, 1073741824}, 0, 0, 18, 1073741824};
    AddInt8(input1.data(), m0_weight0, output.data(), output.size(), &para);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkAddInt8Test, Add2DInt8_test) {
  std::vector<int8_t> input1 = {0, 0, 0, 0, 0, 0};
  std::vector<int8_t> input2 = {0, 0, 0};
  std::vector<int8_t> tile_input1 = {0, 0, 0, 0, 0, 0};
  std::vector<int8_t> tile_input2 = {0, 0, 0, 0, 0, 0};
  std::vector<int8_t> benchmark = {0, 0, 0, 0, 0, 0};
  std::vector<int8_t> output(benchmark.size());
  {
    ArithmeticParameter arith_para = {{}, true, 2, 0, {2, 3}, 6, {1, 3}, 3, {2, 3}, 6};

    ASSERT_EQ(BroadcastAddInt8(input1.data(), input2.data(), tile_input1.data(), tile_input2.data(), output.data(), 6,
                               &arith_para),
              NNACL_OK);
  }
  ASSERT_EQ(output, benchmark);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
