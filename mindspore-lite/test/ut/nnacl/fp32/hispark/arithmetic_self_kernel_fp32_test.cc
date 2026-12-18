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
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/arithmetic_self_kernel_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkArithmeticSelfKernelFp32Test : public ::testing::Test {
 public:
  HiSparkArithmeticSelfKernelFp32Test() {}
};

TEST_F(HiSparkArithmeticSelfKernelFp32Test, AbsIntMixedValues) {
  std::vector<int32_t> input = {1, -2, 3, -4, 0};
  std::vector<int32_t> output(5, 0);
  int ret = ElementAbsInt(input.data(), output.data(), 5);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int32_t> expect = {1, 2, 3, 4, 0};
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, Log1pBasicValues) {
  std::vector<float> input = {0.0f, 0.5f, 1.0f, 2.0f, -0.5f};
  std::vector<float> output(5, 0.0f);
  int ret = ElementLog1p(input.data(), output.data(), 5);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 5; ++i) {
    ASSERT_NEAR(output[i], std::log1p(input[i]), 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, Log1pInputLessThanMinusOneReturnsErr) {
  std::vector<float> input = {0.5f, -2.0f};
  std::vector<float> output(2, 0.0f);
  int ret = ElementLog1p(input.data(), output.data(), 2);
  ASSERT_EQ(ret, NNACL_ERRCODE_LOG_NEGATIVE_OR_ZERO);
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, Log1pMinusOneBoundaryIsNegInf) {
  std::vector<float> input = {-1.0f};
  std::vector<float> output(1, 0.0f);
  int ret = ElementLog1p(input.data(), output.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_TRUE(std::isinf(output[0]) && output[0] < 0.0f);
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, LogicalNotBasic) {
  std::vector<float> input = {0.0f, 1.0f, -2.5f};
  std::vector<float> output(3, 0.0f);
  int ret = ElementLogicalNot(input.data(), output.data(), 3);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 0.0f, 0.0f};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, LogicalNotBoolBasic) {
  // bool vector cannot hand out contiguous storage; use plain arrays.
  const bool input[3] = {true, false, true};
  bool output[3] = {false, false, false};
  int ret = ElementLogicalNotBool(input, output, 3);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], false);
  ASSERT_EQ(output[1], true);
  ASSERT_EQ(output[2], false);
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, NegativeBasic) {
  std::vector<float> input = {1.0f, -2.0f, 0.0f, -0.0f};
  std::vector<float> output(4, 0.0f);
  int ret = ElementNegative(input.data(), output.data(), 4);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {-1.0f, 2.0f, -0.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, NegativeIntBasic) {
  std::vector<int32_t> input = {1, -2, 3, 0};
  std::vector<int32_t> output(4, 0);
  int ret = ElementNegativeInt(input.data(), output.data(), 4);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int32_t> expect = {-1, 2, -3, 0};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, ReciprocalBasic) {
  std::vector<float> input = {2.0f, 4.0f, -2.0f, 1.0f};
  std::vector<float> output(4, 0.0f);
  int ret = ElementReciprocal(input.data(), output.data(), 4);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {0.5f, 0.25f, -0.5f, 1.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, ReciprocalZeroInputReturnsErr) {
  std::vector<float> input = {1.0f, 0.0f};
  std::vector<float> output(2, 0.0f);
  int ret = ElementReciprocal(input.data(), output.data(), 2);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, ErfBasicValues) {
  std::vector<float> input = {0.0f, 0.5f, -1.0f, 2.0f};
  std::vector<float> output(4, 0.0f);
  int ret = ElementErf(input.data(), output.data(), 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_NEAR(output[i], std::erf(input[i]), 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, IsFiniteMixedValues) {
  std::vector<float> input = {1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()};
  bool output[4] = {true, true, true, true};
  int ret = ElementIsFinite(input.data(), output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], true);
  ASSERT_EQ(output[1], false);
  ASSERT_EQ(output[2], false);
  ASSERT_EQ(output[3], false);
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, MishBasicValues) {
  std::vector<float> input = {0.0f, 1.0f, -1.0f, 2.5f, -2.5f};
  std::vector<float> output(5, 0.0f);
  int ret = ElementMish(input.data(), output.data(), 5);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 5; ++i) {
    float expected = input[i] * std::tanh(std::log1p(std::exp(input[i])));
    ASSERT_NEAR(output[i], expected, 1e-3f) << "idx " << i;
  }
}

TEST_F(HiSparkArithmeticSelfKernelFp32Test, MishLargePositiveNoOverflow) {
  std::vector<float> input = {10.0f, 15.0f};
  std::vector<float> output(2, 0.0f);
  int ret = ElementMish(input.data(), output.data(), 2);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 2; ++i) {
    float expected = input[i] * std::tanh(std::log1p(std::exp(input[i])));
    ASSERT_NEAR(output[i], expected, 1e-3f) << "idx " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
