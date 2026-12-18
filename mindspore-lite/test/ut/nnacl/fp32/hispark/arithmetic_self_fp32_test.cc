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
#include "nnacl_c/fp32/exp_fp32.h"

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

int RunExp(const float *input, float *output, int count) {
  ExpFp32(input, output, count);
  return NNACL_OK;
}

struct UnaryStep {
  int (*kernel)(const float *, float *, int);
  Reference reference;
};

void CheckUnary(float low, float high, int rank, const std::vector<UnaryStep> &steps) {
  auto input = MakeInput(low, high, rank);
  std::vector<float> output(kCount);
  for (const auto &step : steps) {
    ASSERT_EQ(step.kernel(input.data(), output.data(), kCount), NNACL_OK);
    // The SIMD cosine uses a degree-10 polynomial on [-pi, pi]. Its first
    // omitted term is bounded by pi^12 / 12! < 0.002. The reciprocal square
    // root estimate has a relative error bound of 1.5 * 2^-12.
    double tolerance = 1e-5;
    if (step.kernel == ElementCos) {
      tolerance = 0.002;
    } else if (step.kernel == ElementRsqrt) {
      tolerance = 0.0004;
    }
    for (int i = 0; i < kCount; ++i) {
      const double expected = step.reference(input[i]);
      ASSERT_NEAR(output[i], expected, tolerance * std::max(1.0, std::abs(expected))) << "index " << i;
    }
    input.swap(output);
  }
}

TEST(HiSparkArithmeticSelfFp32Test, Floor_1D) { CheckUnary(-10.0f, 10.0f, 1, {{ElementFloor, std::floor}}); }

TEST(HiSparkArithmeticSelfFp32Test, Floor_2D) { CheckUnary(-10.0f, 10.0f, 2, {{ElementFloor, std::floor}}); }

TEST(HiSparkArithmeticSelfFp32Test, Floor_3D) { CheckUnary(-10.0f, 10.0f, 3, {{ElementFloor, std::floor}}); }

TEST(HiSparkArithmeticSelfFp32Test, Floor_4D) { CheckUnary(-10.0f, 10.0f, 4, {{ElementFloor, std::floor}}); }

TEST(HiSparkArithmeticSelfFp32Test, Ceil_1D) { CheckUnary(-10.0f, 10.0f, 1, {{ElementCeil, std::ceil}}); }

TEST(HiSparkArithmeticSelfFp32Test, Ceil_2D) { CheckUnary(-10.0f, 10.0f, 2, {{ElementCeil, std::ceil}}); }

TEST(HiSparkArithmeticSelfFp32Test, Ceil_3D) { CheckUnary(-10.0f, 10.0f, 3, {{ElementCeil, std::ceil}}); }

TEST(HiSparkArithmeticSelfFp32Test, Ceil_4D) { CheckUnary(-10.0f, 10.0f, 4, {{ElementCeil, std::ceil}}); }

TEST(HiSparkArithmeticSelfFp32Test, Round_1D) { CheckUnary(-10.0f, 10.0f, 1, {{ElementRound, std::round}}); }

TEST(HiSparkArithmeticSelfFp32Test, Round_2D) { CheckUnary(-10.0f, 10.0f, 2, {{ElementRound, std::round}}); }

TEST(HiSparkArithmeticSelfFp32Test, Round_3D) { CheckUnary(-10.0f, 10.0f, 3, {{ElementRound, std::round}}); }

TEST(HiSparkArithmeticSelfFp32Test, Round_4D) { CheckUnary(-10.0f, 10.0f, 4, {{ElementRound, std::round}}); }

TEST(HiSparkArithmeticSelfFp32Test, Abs_fp32_1D) { CheckUnary(-5.0f, 5.0f, 1, {{ElementAbs, std::fabs}}); }

TEST(HiSparkArithmeticSelfFp32Test, Abs_fp32_2D) { CheckUnary(-5.0f, 5.0f, 2, {{ElementAbs, std::fabs}}); }

TEST(HiSparkArithmeticSelfFp32Test, Abs_fp32_3D) { CheckUnary(-5.0f, 5.0f, 3, {{ElementAbs, std::fabs}}); }

TEST(HiSparkArithmeticSelfFp32Test, Abs_fp32_4D) { CheckUnary(-5.0f, 5.0f, 4, {{ElementAbs, std::fabs}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sin_fp32_1D) { CheckUnary(-6.28f, 6.28f, 1, {{ElementSin, std::sin}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sin_fp32_2D) { CheckUnary(-6.28f, 6.28f, 2, {{ElementSin, std::sin}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sin_fp32_3D) { CheckUnary(-6.28f, 6.28f, 3, {{ElementSin, std::sin}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sin_fp32_4D) { CheckUnary(-6.28f, 6.28f, 4, {{ElementSin, std::sin}}); }

TEST(HiSparkArithmeticSelfFp32Test, Cos_fp32_1D) { CheckUnary(-6.28f, 6.28f, 1, {{ElementCos, std::cos}}); }

TEST(HiSparkArithmeticSelfFp32Test, Cos_fp32_2D) { CheckUnary(-6.28f, 6.28f, 2, {{ElementCos, std::cos}}); }

TEST(HiSparkArithmeticSelfFp32Test, Cos_fp32_3D) { CheckUnary(-6.28f, 6.28f, 3, {{ElementCos, std::cos}}); }

TEST(HiSparkArithmeticSelfFp32Test, Cos_fp32_4D) { CheckUnary(-6.28f, 6.28f, 4, {{ElementCos, std::cos}}); }

TEST(HiSparkArithmeticSelfFp32Test, Exp_fp32_1D) { CheckUnary(-1.0f, 4.0f, 1, {{RunExp, std::exp}}); }

TEST(HiSparkArithmeticSelfFp32Test, Exp_fp32_2D) { CheckUnary(-1.0f, 4.0f, 2, {{RunExp, std::exp}}); }

TEST(HiSparkArithmeticSelfFp32Test, Exp_fp32_3D) { CheckUnary(-1.0f, 4.0f, 3, {{RunExp, std::exp}}); }

TEST(HiSparkArithmeticSelfFp32Test, Exp_fp32_4D) { CheckUnary(-1.0f, 4.0f, 4, {{RunExp, std::exp}}); }

TEST(HiSparkArithmeticSelfFp32Test, Log_fp32_1D) { CheckUnary(0.1f, 5.0f, 1, {{ElementLog, std::log}}); }

TEST(HiSparkArithmeticSelfFp32Test, Log_fp32_2D) { CheckUnary(0.1f, 5.0f, 2, {{ElementLog, std::log}}); }

TEST(HiSparkArithmeticSelfFp32Test, Log_fp32_3D) { CheckUnary(0.1f, 5.0f, 3, {{ElementLog, std::log}}); }

TEST(HiSparkArithmeticSelfFp32Test, Log_fp32_4D) { CheckUnary(0.1f, 5.0f, 4, {{ElementLog, std::log}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sqrt_fp32_1D) { CheckUnary(0.0f, 10.0f, 1, {{ElementSqrt, std::sqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sqrt_fp32_2D) { CheckUnary(0.0f, 10.0f, 2, {{ElementSqrt, std::sqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sqrt_fp32_3D) { CheckUnary(0.0f, 10.0f, 3, {{ElementSqrt, std::sqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Sqrt_fp32_4D) { CheckUnary(0.0f, 10.0f, 4, {{ElementSqrt, std::sqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Rsqrt_fp32_1D) { CheckUnary(0.1f, 5.0f, 1, {{ElementRsqrt, Rsqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Rsqrt_fp32_2D) { CheckUnary(0.1f, 5.0f, 2, {{ElementRsqrt, Rsqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Rsqrt_fp32_3D) { CheckUnary(0.1f, 5.0f, 3, {{ElementRsqrt, Rsqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Rsqrt_fp32_4D) { CheckUnary(0.1f, 5.0f, 4, {{ElementRsqrt, Rsqrt}}); }

TEST(HiSparkArithmeticSelfFp32Test, Square_fp32_1D) { CheckUnary(-5.0f, 5.0f, 1, {{ElementSquare, Square}}); }

TEST(HiSparkArithmeticSelfFp32Test, Square_fp32_2D) { CheckUnary(-5.0f, 5.0f, 2, {{ElementSquare, Square}}); }

TEST(HiSparkArithmeticSelfFp32Test, Square_fp32_3D) { CheckUnary(-5.0f, 5.0f, 3, {{ElementSquare, Square}}); }

TEST(HiSparkArithmeticSelfFp32Test, Square_fp32_4D) { CheckUnary(-5.0f, 5.0f, 4, {{ElementSquare, Square}}); }

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Abs_Round_Square) {
  CheckUnary(-5.0f, 5.0f, 1, {{ElementAbs, std::fabs}, {ElementRound, std::round}, {ElementSquare, Square}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Floor_Abs_Square) {
  CheckUnary(-5.0f, 5.0f, 1, {{ElementFloor, std::floor}, {ElementAbs, std::fabs}, {ElementSquare, Square}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Sin_Cos_Exp_Log) {
  CheckUnary(0.2f, 1.9f, 1,
             {{ElementSin, std::sin}, {ElementCos, std::cos}, {RunExp, std::exp}, {ElementLog, std::log}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Sin_Exp_Log_Sqrt) {
  CheckUnary(0.2f, 1.9f, 1,
             {{ElementSin, std::sin}, {RunExp, std::exp}, {ElementLog, std::log}, {ElementSqrt, std::sqrt}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Sqrt_Rsqrt) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementSqrt, std::sqrt}, {ElementRsqrt, Rsqrt}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Abs_Square) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementAbs, std::fabs}, {ElementSquare, Square}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Sin_Cos) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementSin, std::sin}, {ElementCos, std::cos}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Exp_Log) {
  CheckUnary(0.2f, 1.9f, 1, {{RunExp, std::exp}, {ElementLog, std::log}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Sqrt_Square) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementSqrt, std::sqrt}, {ElementSquare, Square}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Rsqrt_Square) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementRsqrt, Rsqrt}, {ElementSquare, Square}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Floor_Ceil_Round) {
  CheckUnary(0.1f, 4.9f, 1, {{ElementFloor, std::floor}, {ElementCeil, std::ceil}, {ElementRound, std::round}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Abs_Sin_Cos) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementAbs, std::fabs}, {ElementSin, std::sin}, {ElementCos, std::cos}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Exp_Log_Abs) {
  CheckUnary(0.2f, 1.9f, 1, {{RunExp, std::exp}, {ElementLog, std::log}, {ElementAbs, std::fabs}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Log_Exp) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementLog, std::log}, {RunExp, std::exp}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Square_Sqrt) {
  CheckUnary(0.2f, 1.9f, 1, {{ElementSquare, Square}, {ElementSqrt, std::sqrt}});
}

TEST(HiSparkArithmeticSelfFp32Test, Cascade_Eltwise_All) {
  CheckUnary(1.0f, 4.99f, 1,
             {{ElementFloor, std::floor},
              {ElementCeil, std::ceil},
              {ElementRound, std::round},
              {ElementAbs, std::fabs},
              {ElementSin, std::sin},
              {ElementCos, std::cos},
              {RunExp, std::exp},
              {ElementLog, std::log},
              {ElementSqrt, std::sqrt},
              {ElementRsqrt, Rsqrt},
              {ElementSquare, Square}});
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
