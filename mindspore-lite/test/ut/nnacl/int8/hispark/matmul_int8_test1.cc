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
#include "nnacl_c/int8/matmul_int8.h"

#include "ut/nnacl/hispark_compare.h"
#include "ut/nnacl/int8/hispark/matmul_int8_test_utils.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkMatMulInt8Test1 : public ::testing::Test {
 public:
  HiSparkMatMulInt8Test1() {}
};

TEST_F(HiSparkMatMulInt8Test1, testCalcWeightBiasSumsRow) {
  const int stride = 6;
  const int row = 3;
  const int inputZp = 92;
  std::vector<int8_t> weight = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}; /* row = 3, col = 6 */
  std::vector<int32_t> weightSum(6);
  std::vector<int32_t> bias = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> filterZp = {1000, 2000, 3000, 4000, 5000, 6000};
  CalcWeightBiasSums(weight.data(), row, stride, inputZp, filterZp.data(), bias.data(), weightSum.data(), RowMajor,
                     true);
  for (size_t i = 0; i < 6; i++) {
    std::cout << weightSum[i] << std::endl;
  }
  std::vector<int32_t> benchmark = {274069, 549794, 825519, 1101244, 1376969, 1652694};
  bool matmulOk = compare_arrays(weightSum.data(), benchmark.data(), 6, 0.001, 0.99999);
  ASSERT_EQ(matmulOk, true);
}

TEST_F(HiSparkMatMulInt8Test1, testCalcPartWeightBiasSumsRow) {
  const int stride = 6;
  const int row = 3;
  const int curCol = 6;
  const int inputZp = 92;
  std::vector<int8_t> weight = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}; /* row = 3, col = 6 */
  std::vector<int32_t> weightSum(6);
  std::vector<int32_t> bias = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> filterZp = {1000, 2000, 3000, 4000, 5000, 6000};
  std::vector<int32_t> benchmark = {274069, 549794, 825519, 1101244, 1376969, 1652694};
  CalcPartWeightBiasSums(weight.data(), row, stride, curCol, inputZp, filterZp.data(), bias.data(), weightSum.data(),
                         RowMajor, true);
  for (size_t i = 0; i < 6; i++) {
    std::cout << weightSum[i] << std::endl;
  }
  bool matmulOk = compare_arrays(weightSum.data(), benchmark.data(), 6, 0.001, 0.99999);
  ASSERT_EQ(matmulOk, true);
}

TEST_F(HiSparkMatMulInt8Test1, testMatMulInt8_16x4) {
  constexpr int row = 8, col = 8, depth = 16;
  std::vector<int8_t> a(row * depth, 1), b(col * depth, 2);
  std::vector<int32_t> dst(row * col), input_sum(row, 0), bias(col);
  for (int i = 0; i < col; ++i) {
    bias[i] = i + 1;
  }
  MatMulInt8_16x4(a.data(), b.data(), dst.data(), row, col, depth, input_sum.data(), bias.data());
  for (int i = 0; i < row; ++i) {
    for (int j = 0; j < col; ++j) {
      const int index = (j / 4) * row * 4 + i * 4 + j % 4;
      EXPECT_EQ(dst[index], 2 * depth + bias[j]);
    }
  }
}

TEST_F(HiSparkMatMulInt8Test1, testMatMulInt8_4x2_r) {
  constexpr int row = 5, col = 6, depth = 16;
  std::vector<int8_t> a(8 * depth, 1), b(col * depth, 2), dst(row * col);
  std::vector<int32_t> input_sum(8 * col, 0), bias(col), left(col, 1), right(col, 0), multiplier(col, 1 << 30);
  for (int i = 0; i < col; ++i) {
    bias[i] = i + 1;
  }
  MatMulInt8_4x2_r(a.data(), b.data(), dst.data(), row, col, depth, col, input_sum.data(), bias.data(), left.data(),
                   right.data(), multiplier.data(), 23, -128, 127, true);
  for (int i = 0; i < row; ++i) {
    for (int j = 0; j < col; ++j) {
      EXPECT_EQ(dst[i * col + j], 2 * depth + bias[j] + 23);
    }
  }
}

TEST_F(HiSparkMatMulInt8Test1, testRowMajor2Row4x4MajorInt8) {
  const int row = 5;
  const int col = 5;
  std::vector<int8_t> src = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  std::vector<int8_t> dst(80, 0);
  std::vector<int8_t> benchmark = {1,  2, 3, 4, 6,  7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 5, 0, 0, 0,
                                   10, 0, 0, 0, 15, 0, 0, 0, 20, 0,  0,  0,  21, 22, 23, 24, 0, 0, 0, 0};
  RowMajor2Row4x4MajorInt8(src.data(), dst.data(), row, col);
  bool matmulOk = compare_arrays(benchmark.data(), dst.data(), 40, 0.001, 0.99999);
  ASSERT_EQ(matmulOk, true);
}

TEST_F(HiSparkMatMulInt8Test1, testPackInput2Col4x4AndInputSumPert) {
  constexpr int kStride = 8;
  constexpr int kFilterZp = 132;
  constexpr int kCols = 6;
  for (int rows : {5, 8, 9}) {
    const int padded_rows = (rows + 3) / 4 * 4;
    std::vector<int8_t> src(rows * kStride);
    std::vector<int8_t> packed(padded_rows * 8, 0);
    std::vector<int8_t> expected(packed.size(), 0);
    std::vector<int32_t> sums(kCols, 0);
    std::vector<int32_t> expected_sums(kCols, 0);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < kCols; ++c) {
        const int index = r * kStride + c;
        const int8_t value = static_cast<int8_t>(rows == 5 ? index % 16 + 1 : index - 40);
        src[index] = value;
        const int tile_offset = (c / 4) * padded_rows * 4 + (r / 4) * 16;
        expected[tile_offset + (c % 4) * 4 + r % 4] = value;
        expected_sums[c] += value * kFilterZp;
      }
    }
    PackInput2Col4x4AndInputSumPert(src.data(), packed.data(), sums.data(), rows, kCols, kStride, kFilterZp);
    EXPECT_EQ(sums, expected_sums) << "rows=" << rows;
    EXPECT_EQ(packed, expected) << "rows=" << rows;
  }
}

TEST_F(HiSparkMatMulInt8Test1, InputInt8Min) { CheckInt8MatmulTile<4, 4, 16>(INT8_MIN, 2, 0, INT8_MIN); }

TEST_F(HiSparkMatMulInt8Test1, ZpMinus128) { CheckInt8MatmulTile<4, 4, 16>(2, 2, -128, -64); }

TEST_F(HiSparkMatMulInt8Test1, Zp127) { CheckInt8MatmulTile<4, 4, 16>(2, 2, 127, 127); }

TEST_F(HiSparkMatMulInt8Test1, testMatMulInt8_8x8_r) {
  constexpr int rows = 5, cols = 6, depth = 16;
  std::vector<int8_t> a(8 * depth, 1), b(8 * depth, 2), dst(rows * cols);
  std::vector<int32_t> input_sum(64, 0), bias(8), left(8, 1), right(8, 0), multiplier(8, 1 << 30);
  for (int i = 0; i < cols; ++i) {
    bias[i] = i + 1;
  }
  MatMulInt8_8x8_r(a.data(), b.data(), dst.data(), rows, cols, depth, cols, input_sum.data(), bias.data(), left.data(),
                   right.data(), multiplier.data(), 23, -128, 127, true);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      EXPECT_EQ(dst[i * cols + j], 2 * depth + bias[j] + 23);
    }
  }
}

void CheckColumnBiasSums(bool partial) {
  constexpr int rows = 3;
  constexpr int cols = 6;
  constexpr int input_zp = 92;
  const int8_t weight[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  const int32_t bias[] = {1, 2, 3, 4, 5, 6};
  const int32_t filter_zp[] = {10, 20, 30, 40, 50, 60};
  int32_t sums[cols] = {};
  if (partial) {
    CalcPartWeightBiasSums(weight, rows, cols, cols, input_zp, filter_zp, bias, sums, ColMajor, true);
  } else {
    CalcWeightBiasSums(weight, rows, cols, input_zp, filter_zp, bias, sums, ColMajor, true);
  }
  for (int c = 0; c < cols; ++c) {
    // Column c holds three consecutive weights, centered on 3*c + 2.
    ASSERT_EQ(sums[c], bias[c] + rows * input_zp * (filter_zp[c] - (3 * c + 2)));
  }
}
TEST_F(HiSparkMatMulInt8Test1, testCalcWeightBiasSumsCol) { CheckColumnBiasSums(false); }
TEST_F(HiSparkMatMulInt8Test1, testCalcPartWeightBiasSumsCol) { CheckColumnBiasSums(true); }
}  // namespace
}  // namespace hispark
}  // namespace mindspore
