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
#include "nnacl_c/op_base.h"
#include "nnacl_c/fp32/matmul_fp32.h"
#include "nnacl_c/fp32/pack_fp32.h"
#include "nnacl_c/fp32/lstm_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkMatMulFp32Test : public ::testing::Test {
 public:
  HiSparkMatMulFp32Test() {}
};

void RunMatVec(const float *input, const float *weight, float *output, const float *bias, int depth, int col) {
#if defined(ENABLE_ARM32) || defined(__arm__)
  // ARM32 keeps MatVecMulFp32 local to the shared library. LstmMatMul's vector path calls it with ActType_No.
  LstmMatMul(output, input, weight, bias, 1, depth, col, col, true, nullptr);
#else
  MatVecMulFp32(input, weight, output, bias, ActType_No, depth, col);
#endif
}

// benchmark torch
/* import torch
input_data = torch.tensor([1.0, 2.0], dtype=torch.float32)
weight = torch.tensor([[1.0, 0.0], [0.5, 10.0]], dtype=torch.float32)
bias = torch.tensor([0.5, 1.0], dtype=torch.float32)
output = torch.matmul(input_data, weight) + bias
print("matmul output:\n",output) */

TEST_F(HiSparkMatMulFp32Test, Scalar) {
  const int depth = 1;
  const int col = 1;
  std::vector<float> input = {3.0f};
  std::vector<float> weight = {2.0f};
  std::vector<float> bias = {3.5f};
  std::vector<float> benchmark = {9.5f};
  std::vector<float> output = {0.0f};
  RunMatVec(input.data(), weight.data(), output.data(), bias.data(), depth, col);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, Input2DVector) {
  const int depth = 2;
  const int col = 2;
  std::vector<float> input = {1.0f, 2.0f};
  std::vector<float> weight = {1.0f, 0.5f, 0.0f, 10.0f};
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {2.5f, 21.0f};
  std::vector<float> output = {0.0f, 0.0f};
  RunMatVec(input.data(), weight.data(), output.data(), bias.data(), depth, col);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulLowMemoryCase01) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f,
                               1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {16.5f, 209.0f, 48.5f, 545.0f};
  std::vector<float> output = {0.0f, 0.0f, 0.0f, 0.0f};
  MatmulLowMemory(input.data(), weight.data(), output.data(), bias.data(), act_type, depth, row, col, false, false);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulLowMemoryCase02) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f,
                               1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {130.5, 131.0, 314.5, 315.0};
  std::vector<float> output = {0.0f, 0.0f, 0.0f, 0.0f};
  MatmulLowMemory(input.data(), weight.data(), output.data(), bias.data(), act_type, depth, row, col, false, true);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulLowMemoryCase03) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f,
                               1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {28.5, 375.0, 32.5, 417};
  std::vector<float> output = {0.0f, 0.0f, 0.0f, 0.0f};
  MatmulLowMemory(input.data(), weight.data(), output.data(), bias.data(), act_type, depth, row, col, true, false);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulLowMemoryCase04) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f,
                               1.0f, 0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f, 10.0f}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {237.5, 238, 260.5, 261};
  std::vector<float> output = {0.0f, 0.0f, 0.0f, 0.0f};
  MatmulLowMemory(input.data(), weight.data(), output.data(), bias.data(), act_type, depth, row, col, true, true);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulOpt) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  // Logical rows of the original 12x8 packed inputs. Pack them for the active kernel.
  const std::vector<float> lhs = {1, 13, 0, 0, 0, 0, 0, 0, 2, 14, 0, 0, 0, 0, 0, 0};
  const std::vector<float> rhs = {1, 1, 0, 0, 0, 0, 0, 0, 0.5f, 0.5f, 0, 0, 0, 0, 0, 0};
  std::vector<float> input(12 * depth);
  std::vector<float> weight(16 * depth);
  std::vector<float> bias(16);
  bias[0] = 0.5f;
  bias[1] = 1.0f;
  PackLstmInput(lhs.data(), input.data(), row, depth);
  PackLstmWeight(weight.data(), rhs.data(), 1, depth, col, 16, nullptr);
  std::vector<float> benchmark = {14.5, 8, 16.5, 9.0};
  std::vector<float> output = {0.0, 0.0, 0.0, 0.0};
  MatMulOpt(input.data(), weight.data(), output.data(), bias.data(), act_type, depth, row, col, 2, OutType_Nhwc);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), benchmark.size(), 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulOptC8) {
  const int row = 12;
  const int col = 8;
  const int depth = 2;
  const ActType act_type = ActType_No;
  std::vector<float> a = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f, 12.0f,
                          13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f};
  std::vector<float> b = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                          9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
  std::vector<float> c(96, 0.0);
  std::vector<float> benchmark = {118, 132, 146, 160, 174, 188, 202, 216, 128, 144, 160, 176, 192, 208, 224, 240,
                                  138, 156, 174, 192, 210, 228, 246, 264, 148, 168, 188, 208, 228, 248, 268, 288,
                                  158, 180, 202, 224, 246, 268, 290, 312, 168, 192, 216, 240, 264, 288, 312, 336,
                                  178, 204, 230, 256, 282, 308, 334, 360, 188, 216, 244, 272, 300, 328, 356, 384,
                                  198, 228, 258, 288, 318, 348, 378, 408, 208, 240, 272, 304, 336, 368, 400, 432,
                                  218, 252, 286, 320, 354, 388, 422, 456, 228, 264, 300, 336, 372, 408, 444, 480};
  MatMul12x8(a.data(), b.data(), c.data(), nullptr, act_type, depth, row, col, 2, OutType_C8);
  bool matmul_ok = compare_arrays(c.data(), benchmark.data(), 96, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatmulOptTile8) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  // Logical rows of the original 12x8 packed inputs. Pack them for the active kernel.
  const std::vector<float> lhs = {1, 13, 0, 0, 0, 0, 0, 0, 2, 14, 0, 0, 0, 0, 0, 0};
  const std::vector<float> rhs = {1, 1, 0, 0, 0, 0, 0, 0, 0.5f, 0.5f, 0, 0, 0, 0, 0, 0};
  std::vector<float> input(12 * depth);
  std::vector<float> weight(16 * depth);
  std::vector<float> bias(16);
  bias[0] = 0.5f;
  bias[1] = 1.0f;
#if defined(ENABLE_ARM32) || defined(__arm__)
  // The ARM32 Winograd path packs 4 rows and 8 columns, unlike the 12x4 NHWC kernel.
  RowMajor2Col4Major(lhs.data(), input.data(), row, depth);
  RowMajor2Col8Major(rhs.data(), weight.data(), col, depth);
#else
  PackLstmInput(lhs.data(), input.data(), row, depth);
  PackLstmWeight(weight.data(), rhs.data(), 1, depth, col, 16, nullptr);
#endif
  constexpr int kTileCols = 8;
  constexpr int kStride = 2;
  std::vector<float> output(12 * kTileCols * kStride, 0.0f);
  MatMulOpt(input.data(), weight.data(), output.data(), bias.data(), act_type, depth, row, kTileCols, kStride,
            OutType_TileC8);
  const std::vector<float> expected = {14.5f, 8.0f, 16.5f, 9.0f};
  for (int r = 0; r < row; ++r) {
    for (int c = 0; c < col; ++c) {
      EXPECT_FLOAT_EQ(output[r * kTileCols * kStride + c], expected[r * col + c]);
    }
    for (int c = col; c < kTileCols; ++c) {
      EXPECT_FLOAT_EQ(output[r * kTileCols * kStride + c], 0.0f);
    }
  }
}

TEST_F(HiSparkMatMulFp32Test, TestGemmIsNotPack) {
  const int row = 2;
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                              12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 0.0,  0.0,  0.0,  0.0,  0.0,   0.0,
                              0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  0.0,  0.0,  0.0,  0.0}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f,  0.5f, 0.0f, 10.0f, 1.0f,  0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f,
                               10.0f, 1.0f, 0.5f, 0.0f,  10.0f, 0.0,  0.0,  0.0,   0.0,  0.0,  0.0,
                               0.0,   0.0,  0.0,  0.0,   0.0,   0.0,  0.0,  0.0,   0.0,  0.0}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f, 0.0f, 0.0f};
  std::vector<float> benchmark = {1.5, 2.5, 0, 0};
  std::vector<float> output = {0.0, 0.0, 0.0, 0.0};
  GemmIsNotPack(input.data(), weight.data(), output.data(), bias.data(), row, depth, act_type);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestRow1Deep1GemmIsNotPack) {
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                              12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 0.0,  0.0,  0.0,  0.0,  0.0,   0.0,
                              0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  0.0,  0.0,  0.0,  0.0}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f,  0.5f, 0.0f, 10.0f, 1.0f,  0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f,
                               10.0f, 1.0f, 0.5f, 0.0f,  10.0f, 0.0,  0.0,  0.0,   0.0,  0.0,  0.0,
                               0.0,   0.0,  0.0,  0.0,   0.0,   0.0,  0.0,  0.0,   0.0,  0.0}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f, 0.0f, 0.0f};
  std::vector<float> benchmark = {1.5, 1.5, 0, 0};
  std::vector<float> output = {0.0, 0.0, 0.0, 0.0};
  Row1Deep1GemmIsNotPack(input.data(), weight.data(), output.data(), bias.data(), col, depth, act_type);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestRow1Deep1NoBiasGemmIsNotPack) {
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                              12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 0.0,  0.0,  0.0,  0.0,  0.0,   0.0,
                              0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  0.0,  0.0,  0.0,  0.0}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f,  0.5f, 0.0f, 10.0f, 1.0f,  0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f,
                               10.0f, 1.0f, 0.5f, 0.0f,  10.0f, 0.0,  0.0,  0.0,   0.0,  0.0,  0.0,
                               0.0,   0.0,  0.0,  0.0,   0.0,   0.0,  0.0,  0.0,   0.0,  0.0}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f, 0.0f, 0.0f};
  std::vector<float> benchmark = {1.0, 0.5, 0.0, 0.0};
  std::vector<float> output = {0.0, 0.0, 0.0, 0.0};
  Row1Deep1NoBiasGemmIsNotPack(input.data(), weight.data(), output.data(), bias.data(), col, depth, act_type);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestGemmIsNotPackOptimize) {
  const int depth = 8;
  const int col = 2;
  const ActType act_type = ActType_No;
  std::vector<float> input = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
                              12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 0.0,  0.0,  0.0,  0.0,  0.0,   0.0,
                              0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  0.0,  0.0,  0.0,  0.0}; /* Row = 2, Deep = 8 */
  std::vector<float> weight = {1.0f,  0.5f, 0.0f, 10.0f, 1.0f,  0.5f, 0.0f, 10.0f, 1.0f, 0.5f, 0.0f,
                               10.0f, 1.0f, 0.5f, 0.0f,  10.0f, 0.0,  0.0,  0.0,   0.0,  0.0,  0.0,
                               0.0,   0.0,  0.0,  0.0,   0.0,   0.0,  0.0,  0.0,   0.0,  0.0}; /* Deep = 8, Col = 2 */
  std::vector<float> bias = {0.5f, 1.0f, 0.0f, 0.0f};
  std::vector<float> benchmark = {130.5, 314.5, 0, 0};
  std::vector<float> output = {0.0, 0.0, 0.0, 0.0};
  GemmIsNotPackOptimize(input.data(), weight.data(), output.data(), bias.data(), col, depth, act_type);
  bool matmul_ok = compare_arrays(output.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, InputInf) {
  const int depth = 2;
  const int col = 2;
  std::vector<float> input = {INFINITY, INFINITY};
  std::vector<float> weight = {1.0f, 0.5f, 1.0f, 10.0f};
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {INFINITY, INFINITY};
  std::vector<float> output = {0.0f, 0.0f};
  RunMatVec(input.data(), weight.data(), output.data(), bias.data(), depth, col);
  bool equality = vectors_are_all_inf(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMatMulFp32Test, InputMinusInf) {
  const int depth = 2;
  const int col = 2;
  std::vector<float> input = {-INFINITY, -INFINITY};
  std::vector<float> weight = {1.0f, 0.5f, 1.0f, 10.0f};
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {-INFINITY, -INFINITY};
  std::vector<float> output = {0.0f, 0.0f};
  RunMatVec(input.data(), weight.data(), output.data(), bias.data(), depth, col);
  bool equality = vectors_are_all_inf(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMatMulFp32Test, InputNan) {
  const int depth = 2;
  const int col = 2;
  std::vector<float> input = {std::nanf(""), std::nanf("")};
  std::vector<float> weight = {1.0f, 0.5f, 1.0f, 10.0f};
  std::vector<float> bias = {0.5f, 1.0f};
  std::vector<float> benchmark = {std::nanf(""), std::nanf("")};
  std::vector<float> output = {0.0f, 0.0f};
  RunMatVec(input.data(), weight.data(), output.data(), bias.data(), depth, col);
  bool equality = vectors_are_all_nan(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatVecMulFp32Block8) {
  const int depth = 3;
  const int col = 8;
  const ActType act_type = ActType_No;
  std::vector<float> a = {1.0f, 2.0f, 3.0f};
  std::vector<float> b = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f, 10.0f, 11.0f, 12.0f,
                          13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 1.0f, 2.0f,  3.0f,  4.0f};
  std::vector<float> c(8, 0.0f);
  std::vector<float> benchmark = {70.0, 76.0, 82.0, 88.0, 34.0, 40.0, 46.0, 52.0};
  MatVecMulFp32Block8(a.data(), b.data(), c.data(), nullptr, act_type, depth, col);
  bool matmul_ok = compare_arrays(c.data(), benchmark.data(), col, 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

TEST_F(HiSparkMatMulFp32Test, TestMatVecMulNoPackFp32) {
  constexpr int depth = 3000;
  constexpr int cols = 1500;
  std::vector<float> a(depth, 0.0f);
  std::vector<float> b(depth * cols, 0.0f);
  std::vector<float> c(cols, 0.0f);
  std::vector<float> benchmark(cols, 0.0f);
  for (int i = 0; i < 16; ++i) {
    a[i] = static_cast<float>(i + 1);
    b[i] = static_cast<float>(i + 1);
    benchmark[i] = a[0] * b[i];
  }
  a[depth - 1] = 3.0f;
  b.back() = 2.0f;
  benchmark.back() = 6.0f;
  MatVecMulNoPackFp32(a.data(), b.data(), c.data(), nullptr, ActType_No, depth, cols, cols);
  for (int i = 0; i < cols; ++i) {
    ASSERT_EQ(c[i], benchmark[i]);
  }
  // One full block plus a partial block, with bias applied only once.
  constexpr int tail_depth = 1501;
  std::vector<float> x(tail_depth, 1.0f);
  std::vector<float> y(tail_depth, 2.0f);
  float result = 0.0f;
  const float bias = 1.0f;
  MatVecMulNoPackFp32(x.data(), y.data(), &result, &bias, ActType_No, tail_depth, 1, 1);
  EXPECT_EQ(result, 2.0f * tail_depth + bias);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
