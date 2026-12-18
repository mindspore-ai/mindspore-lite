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
#include "nnacl_c/pow_parameter.h"
#include "nnacl_c/int8/power_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkPowerInt8Test : public ::testing::Test {
 public:
  HiSparkPowerInt8Test() {}

 protected:
  static PowQuantArg MakeArg(float in_scale, int32_t in_zp, float exp_scale, int32_t exp_zp, int out_act_min,
                             int out_act_max) {
    PowQuantArg arg;
    arg.in_args_.scale_ = in_scale;
    arg.in_args_.zp_ = in_zp;
    arg.exp_args_.scale_ = exp_scale;
    arg.exp_args_.zp_ = exp_zp;
    arg.out_args_.scale_ = 1;
    arg.out_args_.zp_ = 0;
    arg.output_activation_min_ = out_act_min;
    arg.output_activation_max_ = out_act_max;
    return arg;
  }
};

TEST_F(HiSparkPowerInt8Test, PowerBroadcastScalarExponent) {
  std::vector<int8_t> input = {2, 3, 4, 5};
  std::vector<int8_t> exp = {2};
  std::vector<int8_t> output(4, 0);
  PowQuantArg arg = MakeArg(1, 0, 1, 0, -128, 127);
  // pow(x, 2) with scale=1, shift=0
  int ret = PowerInt8(input.data(), exp.data(), output.data(), 4, &arg, true, 1, 0);
  ASSERT_EQ(ret, 0);
  std::vector<int8_t> expect = {4, 9, 16, 25};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPowerInt8Test, PowerElementwiseExponent) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> exp = {1, 2, 1, 2};
  std::vector<int8_t> output(4, 0);
  PowQuantArg arg = MakeArg(1, 0, 1, 0, -128, 127);
  // pow(x, exp) with scale=1, shift=0
  int ret = PowerInt8(input.data(), exp.data(), output.data(), 4, &arg, false, 1, 0);
  ASSERT_EQ(ret, 0);
  std::vector<int8_t> expect = {1, 4, 3, 16};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPowerInt8Test, PowerWithShiftAndActivationClamp) {
  // power(x + 1, 2) clamped to [-3, 10]
  std::vector<int8_t> input = {0, 1, 2, 3};
  std::vector<int8_t> exp = {2};
  std::vector<int8_t> output(4, 0);
  PowQuantArg arg = MakeArg(1, 0, 1, 0, -3, 10);
  int ret = PowerInt8(input.data(), exp.data(), output.data(), 4, &arg, true, 1, 1);
  ASSERT_EQ(ret, 0);
  std::vector<int8_t> expect = {1, 4, 9, 10};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPowerInt8Test, PowerWithBroadcastParameterNonBroadcast) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> exp = {1, 2, 1, 2};
  std::vector<int8_t> output(4, 0);
  PowQuantArg arg = MakeArg(1, 0, 1, 0, -128, 127);
  PowParameter param = {};
  param.broadcasting_ = false;
  int ret = PowerInt8WithBroadcast(input.data(), exp.data(), output.data(), 4, &arg, 1, 0, &param);
  ASSERT_EQ(ret, 0);
  std::vector<int8_t> expect = {1, 4, 3, 16};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPowerInt8Test, PowerWithBroadcastParameterInvalidDim) {
  std::vector<int8_t> input = {1, 2};
  std::vector<int8_t> exp = {3, 4};
  std::vector<int8_t> output(4, 0);
  PowQuantArg arg = MakeArg(1, 0, 1, 0, -128, 127);
  PowParameter param = {};
  param.broadcasting_ = true;
  param.ndim_ = 0;  // invalid ndim
  int ret = PowerInt8WithBroadcast(input.data(), exp.data(), output.data(), 4, &arg, 1, 0, &param);
  ASSERT_EQ(ret, -1);
}

TEST_F(HiSparkPowerInt8Test, PowerWithBroadcastParameterBroadcasting) {
  // in0 shape {1,2}, in1 shape {2,1} -> out {2,2}
  std::vector<int8_t> input = {1, 2};
  std::vector<int8_t> exp = {3, 4};
  std::vector<int8_t> output(4, 0);
  PowQuantArg arg = MakeArg(1, 0, 1, 0, -128, 127);
  PowParameter param = {};
  param.broadcasting_ = true;
  param.ndim_ = 2;
  param.in_shape0_[0] = 1;
  param.in_shape0_[1] = 2;
  param.in_shape1_[0] = 2;
  param.in_shape1_[1] = 1;
  param.out_shape_[0] = 2;
  param.out_shape_[1] = 2;
  param.in_strides0_[0] = 0;
  param.in_strides0_[1] = 1;
  param.in_strides1_[0] = 1;
  param.in_strides1_[1] = 0;
  param.out_strides_[0] = 2;
  param.out_strides_[1] = 1;
  int ret = PowerInt8WithBroadcast(input.data(), exp.data(), output.data(), 4, &arg, 1, 0, &param);
  ASSERT_EQ(ret, 0);
  std::vector<int8_t> expect = {1, 8, 1, 16};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
