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
#include "nnacl_c/int8/hswish_int8.h"
#include "nnacl_c/int8/fixed_point.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkHSwishInt8Test : public ::testing::Test {
 public:
  HiSparkHSwishInt8Test() {}

 protected:
  // Mirrors the production helpers so expected values are computed with the
  // exact fixed-point semantics of the implementation under test.
  static int16_t RefSaturatingLeftShift(int16_t value, int shift_num) {
    int32_t result = static_cast<int32_t>(value) * (1 << shift_num);
    if (result > SHRT_MAX) {
      return SHRT_MAX;
    }
    if (result < SHRT_MIN) {
      return SHRT_MIN;
    }
    return static_cast<int16_t>(result);
  }

  static int16_t RefDoublingHighMulInt16(int16_t a, int16_t b) {
    if (a == SHRT_MIN && b == SHRT_MIN) {
      return SHRT_MAX;
    }
    int32_t ab = static_cast<int32_t>(a) * static_cast<int32_t>(b);
    int16_t rounding = ab >= 0 ? (1ll << 14) : (1ll - (1ll << 14));
    return static_cast<int16_t>((ab + rounding) / (1ll << 15));
  }

  static int RefDivideByPOT(int x, int exponent) {
    if (exponent > 31) {
      exponent = 31;
    }
    const int mask = (1ll << exponent) - 1;
    const int remainder = x & mask;
    const int threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
  }

  static int8_t RefHSwish(int8_t src, const HswishQuantArg &arg) {
    const int16_t input_value = static_cast<int16_t>(src - arg.input_zp);
    const int16_t input_value_scale = input_value * (1 << 7);
    const int16_t input_value_on_preshift_output_scale =
      RefDoublingHighMulInt16(input_value_scale, arg.output_multiplier_fixedpoint_int16);
    int16_t relu6_value = input_value_scale;
    if (arg.relu6_multiplier_exponent > 0) {
      relu6_value = RefSaturatingLeftShift(relu6_value, arg.relu6_multiplier_exponent - 1);
    }
    relu6_value = RefDoublingHighMulInt16(relu6_value, arg.relu6_multiplier_fixedpoint_int16);
    if (arg.relu6_multiplier_exponent > 0) {
      relu6_value = RefSaturatingLeftShift(relu6_value, 1);
    }
    if (arg.relu6_multiplier_exponent < 0) {
      relu6_value = RefDivideByPOT(relu6_value, -arg.relu6_multiplier_exponent);
    }
    relu6_value = (size_t)(relu6_value + (1 << 15)) >> 1;
    const int16_t preshift_output_value = RefDoublingHighMulInt16(relu6_value, input_value_on_preshift_output_scale);
    int16_t output = static_cast<int16_t>(RefDivideByPOT(preshift_output_value, -arg.output_multiplier_exponent));
    output += arg.output_zp;
    output = output > 127 ? 127 : (output < -128 ? -128 : output);
    return static_cast<int8_t>(output);
  }
};

TEST_F(HiSparkHSwishInt8Test, HSwishBasicValuesWithZeroZp) {
  // The largest positive Q15 multiplier approximates unity.
  HswishQuantArg arg{};
  arg.input_scale = 1.0;
  arg.input_zp = 0;
  arg.output_scale = 1.0;
  arg.output_zp = 0;
  arg.relu6_multiplier_fixedpoint_int16 = std::numeric_limits<int16_t>::max();
  arg.relu6_multiplier_exponent = 0;
  arg.output_multiplier_fixedpoint_int16 = 16384;
  arg.output_multiplier_exponent = 0;

  std::vector<int8_t> input = {0, 1, 10, -1, -10, 100};
  std::vector<int8_t> output(input.size(), 0);
  int ret = HSwishInt8(input.data(), static_cast<int>(input.size()), output.data(), &arg);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefHSwish(input[i], arg)) << "i = " << i << " in " << static_cast<int>(input[i]);
  }
}

TEST_F(HiSparkHSwishInt8Test, HSwishWithZeroPointAndExponents) {
  HswishQuantArg arg{};
  arg.input_scale = 0.5;
  arg.input_zp = -128;
  arg.output_scale = 2.0;
  arg.output_zp = 5;
  arg.relu6_multiplier_fixedpoint_int16 = 16384;
  arg.relu6_multiplier_exponent = 2;
  arg.output_multiplier_fixedpoint_int16 = 8192;
  arg.output_multiplier_exponent = -1;

  std::vector<int8_t> input = {-128, -100, 0, 50, 127};
  std::vector<int8_t> output(input.size(), 0);
  int ret = HSwishInt8(input.data(), static_cast<int>(input.size()), output.data(), &arg);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefHSwish(input[i], arg)) << "i = " << i << " in " << static_cast<int>(input[i]);
  }
}

TEST_F(HiSparkHSwishInt8Test, HSwishSaturatingLeftShiftClamps) {
  // Large input with large positive exponent must saturate instead of wrapping.
  HswishQuantArg arg{};
  arg.input_scale = 1.0;
  arg.input_zp = 0;
  arg.output_scale = 1.0;
  arg.output_zp = 0;
  arg.relu6_multiplier_fixedpoint_int16 = 32767;
  arg.relu6_multiplier_exponent = 8;  // forces SaturatingLeftShift by 7
  arg.output_multiplier_fixedpoint_int16 = 16384;
  arg.output_multiplier_exponent = 0;

  std::vector<int8_t> input = {127, -128};
  std::vector<int8_t> output(input.size(), 0);
  int ret = HSwishInt8(input.data(), static_cast<int>(input.size()), output.data(), &arg);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefHSwish(input[i], arg)) << "i = " << i;
  }
}

TEST_F(HiSparkHSwishInt8Test, HSwishNegativeExponentDivByPOT) {
  HswishQuantArg arg{};
  arg.input_scale = 1.0;
  arg.input_zp = 0;
  arg.output_scale = 1.0;
  arg.output_zp = 0;
  arg.relu6_multiplier_fixedpoint_int16 = std::numeric_limits<int16_t>::max();
  arg.relu6_multiplier_exponent = -3;
  arg.output_multiplier_fixedpoint_int16 = 16384;
  arg.output_multiplier_exponent = -2;

  std::vector<int8_t> input = {-50, -1, 0, 1, 12, 60};
  std::vector<int8_t> output(input.size(), 0);
  int ret = HSwishInt8(input.data(), static_cast<int>(input.size()), output.data(), &arg);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefHSwish(input[i], arg)) << "i = " << i;
  }
}

TEST_F(HiSparkHSwishInt8Test, HSwishSingleElement) {
  HswishQuantArg arg{};
  arg.input_scale = 1.0;
  arg.input_zp = 0;
  arg.output_scale = 1.0;
  arg.output_zp = 0;
  arg.relu6_multiplier_fixedpoint_int16 = std::numeric_limits<int16_t>::max();
  arg.relu6_multiplier_exponent = 0;
  arg.output_multiplier_fixedpoint_int16 = 16384;
  arg.output_multiplier_exponent = 0;

  std::vector<int8_t> input = {3};
  std::vector<int8_t> output(1, -99);
  int ret = HSwishInt8(input.data(), 1, output.data(), &arg);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], RefHSwish(3, arg));
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
