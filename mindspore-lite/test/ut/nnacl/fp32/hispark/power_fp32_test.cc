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
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/power_fp32.h"
#include "nnacl_c/pow_parameter.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkPowerFp32Test : public ::testing::Test {
 public:
  HiSparkPowerFp32Test() {}
};

namespace {
void CheckPower(const std::vector<float> &input, const std::vector<float> &exponent, int len, float scale, float shift,
                bool broadcast) {
  std::vector<float> output(len, 0.0f);
  int ret = Power(input.data(), exponent.data(), output.data(), len, scale, shift, broadcast);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < len; ++i) {
    float exp_val = broadcast ? exponent[0] : exponent[i];
    float ref = std::pow(scale * input[i] + shift, exp_val);
    ASSERT_NEAR(output[i], ref, 1e-3f) << "idx " << i;
  }
}
}  // namespace

TEST_F(HiSparkPowerFp32Test, PowerSingleIntegerExponent) {
  int len = 16;
  std::vector<float> input(len);
  std::vector<float> expo(len);
  for (int i = 0; i < len; ++i) {
    input[i] = 0.5f + i * 0.1f;
    expo[i] = static_cast<float>(i % 3 + 1);
  }
  CheckPower(input, expo, len, 1.0f, 0.0f, false);
}

TEST_F(HiSparkPowerFp32Test, PowerSingleFloatExponent) {
  int len = 16;
  std::vector<float> input(len);
  std::vector<float> expo(len);
  for (int i = 0; i < len; ++i) {
    input[i] = 1.2f + i * 0.1f;
    expo[i] = 0.5f + (i % 3) * 0.25f;
  }
  CheckPower(input, expo, len, 1.0f, 0.0f, false);
}

TEST_F(HiSparkPowerFp32Test, PowerSingleWithScaleShift) {
  int len = 12;
  std::vector<float> input(len);
  std::vector<float> expo(len);
  for (int i = 0; i < len; ++i) {
    input[i] = static_cast<float>(i) * 0.1f;
    expo[i] = 2.0f;
  }
  CheckPower(input, expo, len, 1.5f, 0.25f, false);
}

TEST_F(HiSparkPowerFp32Test, PowerBroadCastInteger) {
  int len = 20;
  std::vector<float> input(len);
  std::vector<float> expo = {3.0f};
  for (int i = 0; i < len; ++i) {
    input[i] = static_cast<float>(i) * 0.1f;
  }
  CheckPower(input, expo, len, 1.0f, 0.0f, true);
}

TEST_F(HiSparkPowerFp32Test, PowerBroadCastFloat) {
  int len = 20;
  std::vector<float> input(len);
  std::vector<float> expo = {0.5f};
  for (int i = 0; i < len; ++i) {
    input[i] = 1.0f + static_cast<float>(i) * 0.1f;
  }
  CheckPower(input, expo, len, 1.0f, 0.0f, true);
}

TEST_F(HiSparkPowerFp32Test, PowerNullPtr) {
  std::vector<float> input(8, 1.0f);
  std::vector<float> output(8, 0.0f);
  ASSERT_EQ(Power(nullptr, input.data(), output.data(), 8, 1.0f, 0.0f, false), NNACL_NULL_PTR);
  ASSERT_EQ(Power(input.data(), nullptr, output.data(), 8, 1.0f, 0.0f, false), NNACL_NULL_PTR);
  ASSERT_EQ(Power(input.data(), input.data(), nullptr, 8, 1.0f, 0.0f, false), NNACL_NULL_PTR);
}

TEST_F(HiSparkPowerFp32Test, PowerWithBroadcastScalar) {
  int len = 10;
  std::vector<float> input(len);
  std::vector<float> output(len);
  PowParameter param{};
  param.broadcasting_ = false;
  for (int i = 0; i < len; ++i) {
    input[i] = static_cast<float>(i) * 0.1f;
  }
  std::vector<float> exponent(len, 2.0f);
  int ret = PowerWithBroadcast(input.data(), exponent.data(), output.data(), len, 1.0f, 0.0f, &param);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < len; ++i) {
    ASSERT_NEAR(output[i], input[i] * input[i], 1e-3f) << "idx " << i;
  }
}

TEST_F(HiSparkPowerFp32Test, PowerWithBroadcastGeneral) {
  int len = 12;
  std::vector<float> input(len);
  std::vector<float> exponent(4);
  std::vector<float> output(len);
  PowParameter param{};
  param.broadcasting_ = true;
  param.ndim_ = 2;
  param.out_shape_[0] = 3;
  param.out_shape_[1] = 4;
  param.in_shape0_[0] = 3;
  param.in_shape0_[1] = 1;
  param.in_shape1_[0] = 1;
  param.in_shape1_[1] = 4;
  param.in_strides0_[0] = 4;
  param.in_strides0_[1] = 1;
  param.in_strides1_[0] = 1;
  param.in_strides1_[1] = 1;
  for (int i = 0; i < len; ++i) {
    input[i] = static_cast<float>(i) * 0.1f + 1.0f;
  }
  exponent[0] = 2.0f;
  exponent[1] = 3.0f;
  exponent[2] = 2.0f;
  exponent[3] = 3.0f;
  int ret = PowerWithBroadcast(input.data(), exponent.data(), output.data(), len, 1.0f, 0.0f, &param);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < len; ++i) {
    int row = i / 4;
    int col = i % 4;
    float x = input[row * 4];
    float ref = std::pow(x, exponent[col]);
    ASSERT_NEAR(output[i], ref, 1e-3f) << "idx " << i;
  }
}

TEST_F(HiSparkPowerFp32Test, PowerWithBroadcastInvalidDim) {
  int len = 8;
  std::vector<float> input(len);
  std::vector<float> exponent(len);
  std::vector<float> output(len);
  PowParameter param{};
  param.broadcasting_ = true;
  param.ndim_ = 0;
  param.out_shape_[0] = 4;
  param.out_strides_[0] = 2;
  ASSERT_EQ(PowerWithBroadcast(input.data(), exponent.data(), output.data(), len, 1.0f, 0.0f, &param),
            NNACL_PARAM_INVALID);
}

TEST_F(HiSparkPowerFp32Test, PowerWithBroadcastNullParam) {
  std::vector<float> input(8, 1.0f);
  std::vector<float> output(8);
  ASSERT_EQ(PowerWithBroadcast(input.data(), input.data(), output.data(), 8, 1.0f, 0.0f, nullptr), NNACL_NULL_PTR);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
