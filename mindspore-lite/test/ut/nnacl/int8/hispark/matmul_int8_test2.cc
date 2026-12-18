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
#include "nnacl_c/int8/matmul_int8.h"

#include "ut/nnacl/hispark_compare.h"
#include "ut/nnacl/int8/hispark/matmul_int8_test_utils.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkMatMulInt8Test2 : public ::testing::Test {
 public:
  HiSparkMatMulInt8Test2() {}
};

TEST_F(HiSparkMatMulInt8Test2, InputScalar) { CheckInt8MatmulTile<1, 1, 1>(2, 2, 0, 4); }

TEST_F(HiSparkMatMulInt8Test2, InputVector) { CheckInt8MatmulTile<4, 4, 16>(2, 2, 0, 64); }

TEST_F(HiSparkMatMulInt8Test2, InputInt8Max) { CheckInt8MatmulTile<4, 4, 16>(2, INT8_MAX, 0, INT8_MAX); }

void CheckMatmulLowMemory(bool transpose_b, bool transpose_a) {
  std::vector<int8_t> originInputs(1 * 64, 0);
  std::vector<int32_t> weightBiasPtr_(8 * 1, 0);
  std::vector<int8_t> originOutputs(1 * 6, 0);
  std::vector<int8_t> weight = {
    -103, -25,  -77, -122, -51, -3,   -97, 49,   18,  -68,  -50,  -85, -73, -37, -70, -26,  -65,  -43, 28,   -95,
    -28,  -66,  -49, 42,   -35, 10,   5,   48,   -30, 3,    -104, -50, -73, 50,  40,  44,   -124, -34, -82,  -16,
    -85,  -63,  -5,  -83,  -84, -127, -12, -15,  -19, -84,  52,   -42, 30,  -98, 49,  -70,  -90,  -67, -122, -25,
    13,   -40,  -3,  -71,  -99, 66,   -70, -74,  -85, -99,  -58,  16,  -13, 21,  -4,  59,   -1,   51,  51,   -24,
    -102, -16,  -62, 12,   50,  -78,  51,  -26,  -44, 98,   -63,  77,  -80, 106, 50,  -124, 75,   -11, 78,   43,
    -50,  72,   107, -66,  -69, -19,  -24, 46,   -49, -69,  44,   -8,  95,  -77, 45,  -127, 63,   107, -4,   -36,
    14,   88,   34,  -81,  -27, -55,  -82, 64,   -30, 31,   -40,  87,  67,  8,   59,  -91,  83,   -39, 82,   110,
    57,   27,   19,  11,   26,  -6,   -40, -41,  -69, 60,   17,   -14, -48, 63,  93,  43,   -37,  3,   -16,  -53,
    -96,  -29,  87,  -74,  127, 106,  15,  -97,  2,   90,   52,   -65, -5,  26,  -75, 17,   -56,  -45, -106, -12,
    -24,  21,   110, -86,  -19, 10,   -46, 30,   115, 67,   -73,  105, 68,  37,  14,  96,   3,    36,  -76,  -64,
    -24,  -66,  -24, -75,  -12, -101, 35,  9,    -69, -41,  -26,  37,  25,  17,  -31, -35,  -60,  8,   70,   2,
    77,   -85,  -19, -92,  -3,  -127, -78, -61,  40,  -3,   -18,  13,  -57, -15, -55, -89,  -15,  98,  -68,  31,
    -7,   66,   64,  -53,  32,  -101, 8,   -61,  -9,  19,   76,   60,  76,  41,  48,  -39,  16,   -87, 49,   -16,
    -52,  -19,  6,   -27,  87,  85,   40,  -56,  -15, 12,   39,   29,  -23, -62, 1,   43,   40,   29,  -88,  40,
    32,   5,    -29, 6,    -91, -103, -29, 55,   81,  27,   -22,  13,  -56, -96, -30, -38,  -104, -94, -127, -70,
    44,   -32,  -17, 11,   -10, -9,   -24, 2,    35,  -127, -35,  52,  71,  -12, -16, 70,   -108, -76, 31,   -79,
    -24,  -63,  -82, 80,   5,   -108, 15,  90,   31,  -85,  45,   -68, -12, -68, 78,  -48,  -27,  87,  7,    -64,
    -74,  -74,  8,   -32,  -67, 73,   -32, -127, 88,  72,   -16,  -25, 83,  -95, -81, 85,   -105, -43, 64,   -115,
    -114, -113, -90, 80,   -33, -22,  -38, 15,   -26, -20,  58,   -88, -20, -20, -19, 82,   70,   62,  -67,  -49,
    -47,  -54,  85,  -54,
  };
  std::vector<int32_t> bias = {-320481, -37863, 63316, -70816, -105629, -133896};
  int32_t tmp_weight_zp = 1;
  CalcInputSums(originInputs.data(), 1, 64, tmp_weight_zp, weightBiasPtr_.data(), RowMajor);
  const int32_t filter_zp[6] = {0, 0, 0, 0, 0, 0};
  const int32_t left_shift[6] = {0, 0, 0, 0, 0, 0};
  const int32_t right_shift[6] = {-9, -9, -10, -9, -9, -9};
  const int32_t multiplier[6] = {1284268351, 1197238817, 1952682041, 1270409989, 1299997195, 1301878292};
  MatmulInt8LowMemory(originInputs.data(), weight.data(), originOutputs.data(), 1, 6, 64, weightBiasPtr_.data(),
                      bias.data(), -128, 127, 50, multiplier, left_shift, right_shift, 6, true, filter_zp, transpose_b,
                      transpose_a);
  std::vector<int8_t> benchmark = {-128, 9, 106, -32, -75, -109};
  bool matmul_ok = compare_arrays(originOutputs.data(), benchmark.data(), 6, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, TestMatmulLowMemoryCase01) { CheckMatmulLowMemory(true, false); }

TEST_F(HiSparkMatMulInt8Test2, TestMatmulLowMemoryCase02) { CheckMatmulLowMemory(false, true); }

TEST_F(HiSparkMatMulInt8Test2, TestMatmulLowMemoryCase03) { CheckMatmulLowMemory(true, true); }

TEST_F(HiSparkMatMulInt8Test2, TestMatmulLowMemoryCase04) { CheckMatmulLowMemory(false, false); }

TEST_F(HiSparkMatMulInt8Test2, TestRowMajor2Row2x16MajorInt8) {
  std::vector<int8_t> originInputs = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0, 0, 0,
                                      0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0,
                                      0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0};
  std::vector<int8_t> originOutputs(1 * 64, 0);
  RowMajor2Row2x16MajorInt8(originInputs.data(), originOutputs.data(), 4, 16);
  std::vector<int8_t> benchmark = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0};
  bool matmul_ok = compare_arrays(originOutputs.data(), benchmark.data(), 64, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, TestRowMajor2Row8x4MajorInt8) {
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  std::vector<int8_t> dst(5 * 16, 0);
  std::vector<int8_t> benchmark = {1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  5,  0,  0,  0,  10, 0,  0,  0};
  RowMajor2Row8x4MajorInt8(src.data(), dst.data(), 5, 5);
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), benchmark.size(), 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, TestRowMajor2Col16x2MajorInt8) {
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  std::vector<int8_t> dst(16 * 6, 0);
  std::vector<int8_t> benchmark(dst.size(), 0);
  for (int row = 0; row < 5; ++row) {
    for (int col = 0; col < 5; ++col) {
      benchmark[col * 16 + row] = src[row * 5 + col];
    }
  }
  RowMajor2Col16x2MajorInt8(src.data(), dst.data(), 5, 5);
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), benchmark.size(), 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, testRowMajor2Col16x4MajorInt8) {
  const int row = 3;
  const int col = 16;
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<int8_t> dst(256, 0);
  std::vector<int8_t> benchmark = {1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 0,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                   0, 0, 6, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  RowMajor2Col16x4MajorInt8(src.data(), dst.data(), row, col);
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), 64, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, testRowMajor2Row4x16MajorInt8) {
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  std::vector<int8_t> dst(16 * 8, 0);
  std::vector<int8_t> benchmark(dst.size(), 0);
  for (int row = 0; row < 5; ++row) {
    for (int col = 0; col < 5; ++col) {
      benchmark[(col / 4) * 64 + row * 4 + col % 4] = src[row * 5 + col];
    }
  }
  RowMajor2Row4x16MajorInt8(src.data(), dst.data(), 5, 5);
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), benchmark.size(), 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, testRowMajor2RowMajor2Col4x4MajorInt8) {
  const int row = 3;
  const int col = 16;
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<int8_t> dst(64, 0);
  std::vector<int8_t> benchmark = {1,  1,  1,  0, 2,  2,  2,  0, 3,  3,  3,  0, 4,  4,  4,  0,  5,  5,  5,  0,  6,  6,
                                   6,  0,  7,  7, 7,  0,  8,  8, 8,  0,  9,  9, 9,  0,  10, 10, 10, 0,  11, 11, 11, 0,
                                   12, 12, 12, 0, 13, 13, 13, 0, 14, 14, 14, 0, 15, 15, 15, 0,  16, 16, 16, 0};
  RowMajor2Col4x4MajorInt8(src.data(), row, col, dst.data());
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), 64, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, testRowMajor2Col4x16MajorPartInt8) {
  const int row = 3;
  const int col = 16;
  const int cur_col = 1;
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<int8_t> dst(64, 0);
  std::vector<int8_t> benchmark{1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  RowMajor2Col4x16MajorPartInt8(src.data(), dst.data(), row, col, cur_col);
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), 64, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulInt8Test2, testRowMajor2Col4x16MajorInt8) {
  const int row = 3;
  const int col = 16;
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                             1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<int8_t> dst(64, 0);
  std::vector<int8_t> benchmark = {1,  1,  1,  0, 2,  2,  2,  0, 3,  3,  3,  0, 4,  4,  4,  0,  5,  5,  5,  0,  6,  6,
                                   6,  0,  7,  7, 7,  0,  8,  8, 8,  0,  9,  9, 9,  0,  10, 10, 10, 0,  11, 11, 11, 0,
                                   12, 12, 12, 0, 13, 13, 13, 0, 14, 14, 14, 0, 15, 15, 15, 0,  16, 16, 16, 0};
  RowMajor2Col4x16MajorInt8(src.data(), dst.data(), row, col);
  bool matmul_ok = compare_arrays(dst.data(), benchmark.data(), 64, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
