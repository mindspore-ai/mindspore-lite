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
#include <cmath>
#include <vector>
#include "nnacl_c/fp32/arithmetic_self_fp32.h"
#include "nnacl_c/int8/arithmetic_self_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

namespace mindspore {
namespace hispark {
namespace {
constexpr int kCount = 8000;
using Reference = double (*)(double);
double Square(double x) { return x * x; }
double Rsqrt(double x) { return 1.0 / std::sqrt(x); }

// Keep the original flattened tensor length. Vary the input grid between ranks,
// including its endpoints, without storing thousands of literals per test.
std::vector<float> MakeInput(float low, float high, int rank) {
  std::vector<float> input(kCount);
  const int intervals = kCount - rank;
  for (int i = 0; i < kCount; ++i) {
    input[i] = low + (high - low) * (i % (intervals + 1)) / intervals;
  }
  return input;
}

struct QuantStep {
  int (*kernel)(const int8_t *, int8_t *, int, ArithSelfQuantArg);
  Reference reference;
  ArithSelfQuantArg param;
};

int QuantizeReference(double value, float scale, int zero_point) {
  return static_cast<int>(std::max(-128.0, std::min(127.0, std::round(value / scale) + zero_point)));
}

std::vector<int8_t> QuantizedInput() {
  std::vector<int8_t> input(kCount);
  for (int i = 0; i < kCount; ++i) {
    input[i] = static_cast<int8_t>(i % 255 - 127);
  }
  return input;
}

void CheckQuantized(std::vector<int8_t> input, const std::vector<QuantStep> &steps) {
  std::vector<int8_t> output(kCount);
  for (const auto &step : steps) {
    const auto &param = step.param;
    ASSERT_EQ(step.kernel(input.data(), output.data(), kCount, param), NNACL_OK);
    for (int i = 0; i < kCount; ++i) {
      // The arithmetic kernels take the negated input zero point as an offset.
      const double value = (input[i] + param.in_args_.zp_) * static_cast<double>(param.in_args_.scale_);
      const double expected = step.reference(value);
      ASSERT_TRUE(std::isfinite(expected));
      const int quantized = QuantizeReference(expected, param.out_args_.scale_, param.out_args_.zp_);
      // Fixed-point multipliers and single-precision rounding can differ by one code.
      ASSERT_LE(std::abs(output[i] - quantized), 1) << "index " << i;
    }
    input.swap(output);
  }
  std::vector<float> decoded(kCount);
  const auto &last = steps.back().param.out_args_;
  ASSERT_EQ(DoDequantizeInt8ToFp32(input.data(), decoded.data(), last.scale_, last.zp_, kCount), NNACL_OK);
  for (int i = 0; i < kCount; ++i) {
    ASSERT_FLOAT_EQ(decoded[i], (input[i] - last.zp_) * last.scale_);
  }
}

void CheckSelfQuant(float low, float high, int rank, const std::vector<QuantStep> &steps) {
  const auto values = MakeInput(low, high, rank);
  const auto &first = steps.front().param.in_args_;
  std::vector<int8_t> input(kCount);
  ASSERT_EQ(DoQuantizeFp32ToInt8(values.data(), input.data(), first.scale_, -first.zp_, kCount, -128, 127), NNACL_OK);
  for (int i = 0; i < kCount; ++i) {
    ASSERT_LE(std::abs(input[i] - QuantizeReference(values[i], first.scale_, -first.zp_)), 1);
  }
  CheckQuantized(input, steps);
}

void CheckFloatFallback(int (*kernel)(const float *, float *, int), Reference reference, const QuantArg &src,
                        const QuantArg &dst) {
  const auto input = QuantizedInput();
  std::vector<float> decoded(kCount), result(kCount);
  std::vector<int8_t> output(kCount);
  ASSERT_EQ(DoDequantizeInt8ToFp32(input.data(), decoded.data(), src.scale_, src.zp_, kCount), NNACL_OK);
  ASSERT_EQ(kernel(decoded.data(), result.data(), kCount), NNACL_OK);
  ASSERT_EQ(DoQuantizeFp32ToInt8(result.data(), output.data(), dst.scale_, dst.zp_, kCount, -128, 127), NNACL_OK);
  for (int i = 0; i < kCount; ++i) {
    const double expected = reference((input[i] - src.zp_) * static_cast<double>(src.scale_));
    ASSERT_TRUE(std::isfinite(expected));
    ASSERT_LE(std::abs(output[i] - QuantizeReference(expected, dst.scale_, dst.zp_)), 1) << "index " << i;
  }
}

TEST(HiSparkArithmeticSelfInt8Test, Floor_SeltQuant_1D) {
  CheckSelfQuant(-10.0f, 10.0f, 1, {{Int8ElementFloor, std::floor, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Floor_SeltQuant_2D) {
  CheckSelfQuant(-10.0f, 10.0f, 2, {{Int8ElementFloor, std::floor, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Floor_SeltQuant_3D) {
  CheckSelfQuant(-10.0f, 10.0f, 3, {{Int8ElementFloor, std::floor, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Floor_SeltQuant_4D) {
  CheckSelfQuant(-10.0f, 10.0f, 4, {{Int8ElementFloor, std::floor, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Ceil_SeltQuant_1D) {
  CheckSelfQuant(-10.0f, 10.0f, 1, {{Int8ElementCeil, std::ceil, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Ceil_SeltQuant_2D) {
  CheckSelfQuant(-10.0f, 10.0f, 2, {{Int8ElementCeil, std::ceil, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Ceil_SeltQuant_3D) {
  CheckSelfQuant(-10.0f, 10.0f, 3, {{Int8ElementCeil, std::ceil, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Ceil_SeltQuant_4D) {
  CheckSelfQuant(-10.0f, 10.0f, 4, {{Int8ElementCeil, std::ceil, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Round_SeltQuant_1D) {
  CheckSelfQuant(-10.0f, 10.0f, 1, {{Int8ElementRound, std::round, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Round_SeltQuant_2D) {
  CheckSelfQuant(-10.0f, 10.0f, 2, {{Int8ElementRound, std::round, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Round_SeltQuant_3D) {
  CheckSelfQuant(-10.0f, 10.0f, 3, {{Int8ElementRound, std::round, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Round_SeltQuant_4D) {
  CheckSelfQuant(-10.0f, 10.0f, 4, {{Int8ElementRound, std::round, {{1, 0}, {1, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Abs_SeltQuant_1D) {
  CheckSelfQuant(-5.0f, 5.0f, 1, {{Int8ElementAbs, std::fabs, {{1, 0}, {0.501961f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Abs_SeltQuant_2D) {
  CheckSelfQuant(-5.0f, 5.0f, 2, {{Int8ElementAbs, std::fabs, {{1, 0}, {0.501961f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Abs_SeltQuant_3D) {
  CheckSelfQuant(-5.0f, 5.0f, 3, {{Int8ElementAbs, std::fabs, {{1, 0}, {0.501961f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Abs_SeltQuant_4D) {
  CheckSelfQuant(-5.0f, 5.0f, 4, {{Int8ElementAbs, std::fabs, {{1, 0}, {0.501961f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sin_SeltQuant_1D) {
  CheckSelfQuant(-6.28f, 6.28f, 1, {{Int8ElementSin, std::sin, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sin_SeltQuant_2D) {
  CheckSelfQuant(-6.28f, 6.28f, 2, {{Int8ElementSin, std::sin, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sin_SeltQuant_3D) {
  CheckSelfQuant(-6.28f, 6.28f, 3, {{Int8ElementSin, std::sin, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sin_SeltQuant_4D) {
  CheckSelfQuant(-6.28f, 6.28f, 4, {{Int8ElementSin, std::sin, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Cos_SeltQuant_1D) {
  CheckSelfQuant(-6.28f, 6.28f, 1, {{Int8ElementCos, std::cos, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Cos_SeltQuant_2D) {
  CheckSelfQuant(-6.28f, 6.28f, 2, {{Int8ElementCos, std::cos, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Cos_SeltQuant_3D) {
  CheckSelfQuant(-6.28f, 6.28f, 3, {{Int8ElementCos, std::cos, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Cos_SeltQuant_4D) {
  CheckSelfQuant(-6.28f, 6.28f, 4, {{Int8ElementCos, std::cos, {{1, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Exp_SeltQuant_1D) {
  CheckSelfQuant(-1.0f, 4.0f, 1,
                 {{Int8ElementExp, std::exp, {{0.0392157f, 0}, {0.582013f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Exp_SeltQuant_2D) {
  CheckSelfQuant(-1.0f, 4.0f, 2,
                 {{Int8ElementExp, std::exp, {{0.0392157f, 0}, {0.582013f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Exp_SeltQuant_3D) {
  CheckSelfQuant(-1.0f, 4.0f, 3,
                 {{Int8ElementExp, std::exp, {{0.0392157f, 0}, {0.582013f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Exp_SeltQuant_4D) {
  CheckSelfQuant(-1.0f, 4.0f, 4,
                 {{Int8ElementExp, std::exp, {{0.0392157f, 0}, {0.582013f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Log_SeltQuant_1D) {
  CheckSelfQuant(0.1f, 5.0f, 1, {{Int8ElementLog, std::log, {{0.0196078f, 128}, {0.06049f, 100}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Log_SeltQuant_2D) {
  CheckSelfQuant(0.1f, 5.0f, 2, {{Int8ElementLog, std::log, {{0.0196078f, 128}, {0.06049f, 100}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Log_SeltQuant_3D) {
  CheckSelfQuant(0.1f, 5.0f, 3, {{Int8ElementLog, std::log, {{0.0196078f, 128}, {0.06049f, 100}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Log_SeltQuant_4D) {
  CheckSelfQuant(0.1f, 5.0f, 4, {{Int8ElementLog, std::log, {{0.0196078f, 128}, {0.06049f, 100}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sqrt_SeltQuant_1D) {
  CheckSelfQuant(0.0f, 10.0f, 1,
                 {{Int8ElementSqrt, std::sqrt, {{0.498039f, 128}, {0.0441938f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sqrt_SeltQuant_2D) {
  CheckSelfQuant(0.0f, 10.0f, 2,
                 {{Int8ElementSqrt, std::sqrt, {{0.498039f, 128}, {0.0441938f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sqrt_SeltQuant_3D) {
  CheckSelfQuant(0.0f, 10.0f, 3,
                 {{Int8ElementSqrt, std::sqrt, {{0.498039f, 128}, {0.0441938f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sqrt_SeltQuant_4D) {
  CheckSelfQuant(0.0f, 10.0f, 4,
                 {{Int8ElementSqrt, std::sqrt, {{0.498039f, 128}, {0.0441938f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Rsqrt_SeltQuant_1D) {
  CheckSelfQuant(0.1f, 5.0f, 1,
                 {{Int8ElementRsqrt, Rsqrt, {{0.0196078f, 128}, {0.0392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Rsqrt_SeltQuant_2D) {
  CheckSelfQuant(0.1f, 5.0f, 2,
                 {{Int8ElementRsqrt, Rsqrt, {{0.0196078f, 128}, {0.0392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Rsqrt_SeltQuant_3D) {
  CheckSelfQuant(0.1f, 5.0f, 3,
                 {{Int8ElementRsqrt, Rsqrt, {{0.0196078f, 128}, {0.0392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Rsqrt_SeltQuant_4D) {
  CheckSelfQuant(0.1f, 5.0f, 4,
                 {{Int8ElementRsqrt, Rsqrt, {{0.0196078f, 128}, {0.0392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Square_SeltQuant_1D) {
  CheckSelfQuant(-5.0f, 5.0f, 1,
                 {{Int8ElementSquare, Square, {{0.0392157f, 0}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 5}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Square_SeltQuant_2D) {
  CheckSelfQuant(-5.0f, 5.0f, 2,
                 {{Int8ElementSquare, Square, {{0.0392157f, 0}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 5}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Square_SeltQuant_3D) {
  CheckSelfQuant(-5.0f, 5.0f, 3,
                 {{Int8ElementSquare, Square, {{0.0392157f, 0}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 5}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Square_SeltQuant_4D) {
  CheckSelfQuant(-5.0f, 5.0f, 4,
                 {{Int8ElementSquare, Square, {{0.0392157f, 0}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 5}}});
}

TEST(HiSparkArithmeticSelfInt8Test, AbsRoundSquare_CascadeSeltQuant_01) {
  CheckSelfQuant(-5.0f, 5.0f, 1,
                 {{Int8ElementAbs, std::fabs, {{0.0392157f, 0}, {0.0196078f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementRound, std::round, {{0.0196078f, 128}, {0.0196078f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSquare, Square, {{0.0196078f, 128}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 7}}});
}

TEST(HiSparkArithmeticSelfInt8Test, FloorAbsSquare_CascadeSeltQuant_01) {
  CheckSelfQuant(-5.0f, 5.0f, 1,
                 {{Int8ElementFloor, std::floor, {{0.0392157f, 0}, {0.0392157f, 0}, -128, 127, 0, 0, 0}},
                  {Int8ElementAbs, std::fabs, {{0.0392157f, 0}, {0.0196078f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSquare, Square, {{0.0196078f, 128}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 7}}});
}

TEST(HiSparkArithmeticSelfInt8Test, SinCosExpLog_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementSin, std::sin, {{0.0196078f, 128}, {0.00784314f, 0}, -128, 127, 0, 0, 0}},
                  {Int8ElementCos, std::cos, {{0.00784314f, 0}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementExp, std::exp, {{0.00392157f, 128}, {0.0106599f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementLog, std::log, {{0.0106599f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, SinExpLogSqrt_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementSin, std::sin, {{0.00392157f, 128}, {0.00329989f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementExp, std::exp, {{0.00329989f, 128}, {0.00909716f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementLog, std::log, {{0.00909716f, 128}, {0.00329989f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSqrt, std::sqrt, {{0.00329989f, 128}, {0.00359732f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, SqrtRsqrt_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementSqrt, std::sqrt, {{0.0196078f, 128}, {0.00876889f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementRsqrt, Rsqrt, {{0.00876889f, 128}, {0.0124011f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, AbsSinCos_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementAbs, std::fabs, {{0.0392157f, 0}, {0.0196078f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSin, std::sin, {{0.0196078f, 128}, {0.00784314f, 0}, -128, 127, 0, 0, 0}},
                  {Int8ElementCos, std::cos, {{0.00784314f, 0}, {0.00392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, AbsSquare_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementAbs, std::fabs, {{0.0392157f, 0}, {0.0196078f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSquare, Square, {{0.0196078f, 128}, {0.0980392f, -128}, -128, 127, 1077952640, 0, 7}}});
}

TEST(HiSparkArithmeticSelfInt8Test, ExpLog_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementExp, std::exp, {{0.00784314f, 128}, {0.0289767f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementLog, std::log, {{0.0289767f, 128}, {0.00784314f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, ExpLogAbs_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementExp, std::exp, {{0.00784314f, 128}, {0.0289767f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementLog, std::log, {{0.0289767f, 128}, {0.00784314f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementAbs, std::fabs, {{0.00784314f, 128}, {0.00784314f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, FloorCeilRound_CascadeSeltQuant_01) {
  CheckSelfQuant(0.1f, 4.9f, 1,
                 {{Int8ElementFloor, std::floor, {{0.0392157f, 0}, {0.0392157f, 0}, -128, 127, 0, 0, 0}},
                  {Int8ElementCeil, std::ceil, {{0.0392157f, 0}, {0.0392157f, 0}, -128, 127, 0, 0, 0}},
                  {Int8ElementRound, std::round, {{0.0392157f, 0}, {0.0392157f, 0}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, LogExp_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementLog, std::log, {{0.00784314f, 128}, {0.0207777f, 94}, -128, 127, 0, 0, 0}},
                  {Int8ElementExp, std::exp, {{0.0207777f, -94}, {0.00784314f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, RsqrtSquare_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementRsqrt, Rsqrt, {{0.00784314f, 128}, {0.0392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSquare, Square, {{0.0392157f, 128}, {0.392157f, -128}, -128, 127, 1077952640, 0, 7}}});
}

TEST(HiSparkArithmeticSelfInt8Test, SinCos_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementSin, std::sin, {{0.0392157f, 0}, {0.00784314f, 0}, -128, 127, 0, 0, 0}},
                  {Int8ElementCos, std::cos, {{0.00784314f, 0}, {0.00392157f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, SqrtSquare_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementSqrt, std::sqrt, {{0.00784314f, 128}, {0.00554594f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSquare, Square, {{0.00554594f, 128}, {0.00784314f, -128}, -128, 127, 1077952640, 0, 7}}});
}

TEST(HiSparkArithmeticSelfInt8Test, SquareSqrt_CascadeSeltQuant_01) {
  CheckSelfQuant(0.2f, 1.9f, 1,
                 {{Int8ElementSquare, Square, {{0.00784314f, 128}, {0.0156863f, -128}, -128, 127, 1077952640, 0, 7}},
                  {Int8ElementSqrt, std::sqrt, {{0.0156863f, 128}, {0.00784314f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Eltwise_All_CascadeSeltQuant_01) {
  CheckSelfQuant(1.0f, 4.99f, 1,
                 {{Int8ElementFloor, std::floor, {{0.00392157f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementCeil, std::ceil, {{0.00392157f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementRound, std::round, {{0.00392157f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementAbs, std::fabs, {{0.00392157f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSin, std::sin, {{0.00392157f, 128}, {0.00329989f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementCos, std::cos, {{0.00329989f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementExp, std::exp, {{0.00392157f, 128}, {0.0106599f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementLog, std::log, {{0.0106599f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSqrt, std::sqrt, {{0.00392157f, 128}, {0.00392157f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementRsqrt, Rsqrt, {{0.00392157f, 128}, {0.00434042f, -128}, -128, 127, 0, 0, 0}},
                  {Int8ElementSquare, Square, {{0.00434042f, 128}, {0.004804f, -128}, -128, 127, 1077952512, 0, 7}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Abs_ThirdPartyQuant_01) {
  CheckQuantized(QuantizedInput(),
                 {{Int8ElementAbs, std::fabs, {{0.0392138f, 0}, {0.0196077f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Ceil_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementCeil, std::ceil, {0.0392148867f, 0}, {0.0352941193f, -15});
}

TEST(HiSparkArithmeticSelfInt8Test, Cos_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementCos, std::cos, {0.0392148495f, -1}, {0.0078431377f, -1});
}

TEST(HiSparkArithmeticSelfInt8Test, Exp_ThirdPartyQuant_01) {
  CheckQuantized(QuantizedInput(),
                 {{Int8ElementExp, std::exp, {{0.0392153f, 0}, {0.581967f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Floor_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementFloor, std::floor, {0.0392140485f, -1}, {0.0352941193f, 14});
}

TEST(HiSparkArithmeticSelfInt8Test, Log_ThirdPartyQuant_01) {
  CheckQuantized(QuantizedInput(),
                 {{Int8ElementLog, std::log, {{0.0196078f, 128}, {0.0243667f, 61}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Round_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementRound, std::round, {0.0392142273f, -1}, {0.0392156877f, -1});
}

TEST(HiSparkArithmeticSelfInt8Test, Rsqrt_ThirdPartyQuant_01) {
  CheckQuantized(QuantizedInput(),
                 {{Int8ElementRsqrt, Rsqrt, {{0.0196067f, 128}, {0.0390046f, -128}, -128, 127, 0, 0, 0}}});
}

TEST(HiSparkArithmeticSelfInt8Test, Sin_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementSin, std::sin, {0.0392154977f, -1}, {0.0078431377f, -1});
}

TEST(HiSparkArithmeticSelfInt8Test, Sqrt_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementSqrt, std::sqrt, {0.0196077935f, -128}, {0.0087688826f, -128});
}

TEST(HiSparkArithmeticSelfInt8Test, Square_ThirdPartyQuant_01) {
  CheckFloatFallback(ElementSquare, Square, {0.0392144583f, 0}, {0.098036468f, -128});
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
