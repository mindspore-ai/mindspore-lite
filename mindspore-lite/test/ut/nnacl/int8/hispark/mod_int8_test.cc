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
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/mod_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkModInt8Test : public ::testing::Test {
 public:
  HiSparkModInt8Test() {}

 protected:
  // Reference using float: a % b with python-style/ c-mod semantics, then simple
  // requant with multiplier selected so quant_val ~ (a % b) * multiplier / 2^31.
  static int8_t RefElement(int32_t a, int32_t b, int32_t fp_sem, int32_t act_min, int32_t act_max) {
    if (b == 0) {
      return 0;
    }
    int32_t mod = a % b;
    if (fp_sem == 0) {
      if ((mod < 0 && b > 0) || (mod > 0 && b < 0)) {
        mod += b;
      }
    }
    return static_cast<int8_t>(mod);
  }
};

TEST_F(HiSparkModInt8Test, BasicModulo) {
  std::vector<int8_t> input0 = {7, -7, 10, -10, 15, -15};
  std::vector<int8_t> input1 = {3, 3, 4, 4, 5, 5};
  std::vector<int8_t> output(6, 0);
  ModQuantArg arg;
  arg.in0_args_.scale_ = 1;
  arg.in0_args_.zp_ = 0;
  arg.in1_args_.scale_ = 1;
  arg.in1_args_.zp_ = 0;
  arg.out_args_.scale_ = 1;
  arg.out_args_.zp_ = 0;
  arg.output_activation_min_ = -128;
  arg.output_activation_max_ = 127;
  arg.output_multiplier_ = 1073741824;  // 2^30
  arg.output_shift_ = 1;                // left shift 1 -> approx identity
  arg.fmod_ = 0;                        // python-style
  int ret = ElementModInt8(input0.data(), input1.data(), output.data(), 6, &arg);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 2, 2, 0, 0};
  ASSERT_EQ(output[0], 1);
  // -7 % 3 -> python sign follows divisor -> 2
  ASSERT_EQ(output[1], 2);
  // 10 % 4 -> 2, -10 % 4 (python) -> 2
  ASSERT_EQ(output[2], 2);
  ASSERT_EQ(output[3], 2);
  // 15 % 5 -> 0, -15 % 5 -> 0
  ASSERT_EQ(output[4], 0);
  ASSERT_EQ(output[5], 0);
  (void)expect;
}

TEST_F(HiSparkModInt8Test, CFmodSemantics) {
  std::vector<int8_t> input0 = {-7, -10, -15};
  std::vector<int8_t> input1 = {3, 4, 5};
  std::vector<int8_t> output(3, 0);
  ModQuantArg arg;
  arg.in0_args_.scale_ = 1;
  arg.in0_args_.zp_ = 0;
  arg.in1_args_.scale_ = 1;
  arg.in1_args_.zp_ = 0;
  arg.out_args_.scale_ = 1;
  arg.out_args_.zp_ = 0;
  arg.output_activation_min_ = -128;
  arg.output_activation_max_ = 127;
  arg.output_multiplier_ = 1073741824;
  arg.output_shift_ = 1;
  arg.fmod_ = 1;  // C fmod semantics: dividend sign
  int ret = ElementModInt8(input0.data(), input1.data(), output.data(), 3, &arg);
  ASSERT_EQ(ret, NNACL_OK);
  // -7 % 3 = -1, -10 % 4 = -2, -15 % 5 = 0
  ASSERT_EQ(output[0], -1);
  ASSERT_EQ(output[1], -2);
  ASSERT_EQ(output[2], 0);
}

TEST_F(HiSparkModInt8Test, DivisorZeroReturnsError) {
  std::vector<int8_t> input0 = {7, 8};
  std::vector<int8_t> input1 = {3, 0};
  std::vector<int8_t> output(2, 0);
  ModQuantArg arg = {};
  arg.in0_args_.scale_ = 1;
  arg.in1_args_.scale_ = 1;
  arg.out_args_.scale_ = 1;
  arg.output_activation_min_ = -128;
  arg.output_activation_max_ = 127;
  arg.output_multiplier_ = 1073741824;
  arg.output_shift_ = 1;
  arg.fmod_ = 0;
  int ret = ElementModInt8(input0.data(), input1.data(), output.data(), 2, &arg);
  ASSERT_EQ(ret, NNACL_ERRCODE_DIVISOR_ZERO);
}

TEST_F(HiSparkModInt8Test, NonZeroInputZp) {
  std::vector<int8_t> input0 = {7, 8, 9};
  std::vector<int8_t> input1 = {3, 3, 3};
  std::vector<int8_t> output(3, 0);
  ModQuantArg arg;
  arg.in0_args_.scale_ = 1;
  arg.in0_args_.zp_ = -10;  // negated zero point stored -> zp + x
  arg.in1_args_.scale_ = 1;
  arg.in1_args_.zp_ = 0;
  arg.out_args_.scale_ = 1;
  arg.out_args_.zp_ = 0;
  arg.output_activation_min_ = -128;
  arg.output_activation_max_ = 127;
  arg.output_multiplier_ = 1073741824;
  arg.output_shift_ = 1;
  arg.fmod_ = 0;
  int ret = ElementModInt8(input0.data(), input1.data(), output.data(), 3, &arg);
  ASSERT_EQ(ret, NNACL_OK);
  // a = zp0 + x: { -3, -2, -1 }, python mod 3 -> {0, 1, 2}
  ASSERT_EQ(output[0], 0);
  ASSERT_EQ(output[1], 1);
  ASSERT_EQ(output[2], 2);
}

TEST_F(HiSparkModInt8Test, NegativeShiftRightPath) {
  // shift < 0 -> multiply then right shift
  std::vector<int8_t> input0 = {10, 20, 30};
  std::vector<int8_t> input1 = {6, 6, 7};
  std::vector<int8_t> output(3, 0);
  ModQuantArg arg;
  arg.in0_args_.scale_ = 1;
  arg.in0_args_.zp_ = 0;
  arg.in1_args_.scale_ = 1;
  arg.in1_args_.zp_ = 0;
  arg.out_args_.scale_ = 4;
  arg.out_args_.zp_ = 0;
  arg.output_activation_min_ = -128;
  arg.output_activation_max_ = 127;
  arg.output_multiplier_ = 1073741824;  // 2^30
  arg.output_shift_ = -1;               // half multiplier and one right shift
  arg.fmod_ = 0;
  int ret = ElementModInt8(input0.data(), input1.data(), output.data(), 3, &arg);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 1);
  ASSERT_EQ(output[1], 1);
  ASSERT_EQ(output[2], 1);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
