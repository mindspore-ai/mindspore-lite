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
#include <cstdint>
#include <vector>
#include "nnacl_c/int8/scale_int8.h"
#include "nnacl_c/scale_parameter.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
namespace {
const int32_t kHalfMultiplier = 1073741824;  // 2^30

int32_t SaturatingRoundingDoublingHighMulRef(int32_t a, int32_t b) {
  if (a == INT32_MIN && b == INT32_MIN) {
    return INT32_MAX;
  }
  const int64_t ab = static_cast<int64_t>(a) * b;
  const int64_t rounding = ab >= 0 ? (1ll << 30) : (1ll - (1ll << 30));
  return static_cast<int32_t>((ab + rounding) / (1ll << 31));
}

int32_t RoundingDivideByPOTRef(int32_t x, int32_t exponent) {
  if (exponent > 31) {
    exponent = 31;
  }
  const int32_t mask = (1ll << exponent) - 1;
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

int32_t ScaleMulRef(int64_t input0, int64_t input1, const QuantMulArg &mul_arg) {
  const int64_t product = input0 * input1 * (1 << mul_arg.left_shift_);
  const int32_t doubled = SaturatingRoundingDoublingHighMulRef(static_cast<int32_t>(product), mul_arg.multiplier_);
  return RoundingDivideByPOTRef(doubled, mul_arg.right_shift_);
}

int8_t ClipRef(int32_t value, int32_t mini, int32_t maxi) {
  value = value > maxi ? maxi : value;
  value = value < mini ? mini : value;
  return static_cast<int8_t>(value);
}
}  // namespace

class HiSparkScaleInt8Test : public ::testing::Test {
 public:
  HiSparkScaleInt8Test() {}
};

/**
 * 场景: DoScaleInt8 无偏置, out = in*scale/2, 不触发裁剪
 * 预期: 输出等于参考公式的结果
 */
TEST_F(HiSparkScaleInt8Test, DoScaleInt8Basic) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 0;
  scale_param.scale_zp_ = 0;
  scale_param.output_zp_ = 0;
  scale_param.output_activation_min_ = -128;
  scale_param.output_activation_max_ = 127;
  std::vector<int8_t> input = {2, 4, 6, 8, 10};
  std::vector<int8_t> scale = {5, 5, 5, 5, 5};
  std::vector<int8_t> output(5, 0);
  DoScaleInt8(input.data(), output.data(), scale.data(), &scale_param, 5);
  for (int i = 0; i < 5; ++i) {
    const int32_t mul =
      ScaleMulRef(input[i] + scale_param.input_zp_, scale[i] + scale_param.scale_zp_, scale_param.scale_mul_arg_);
    const int8_t expect =
      ClipRef(mul + scale_param.output_zp_, scale_param.output_activation_min_, scale_param.output_activation_max_);
    ASSERT_EQ(output[i], expect) << "position " << i;
  }
}

/**
 * 场景: DoScaleInt8 激活函数裁剪
 * 预期: 结果被限制在 [0, 20]
 */
TEST_F(HiSparkScaleInt8Test, DoScaleInt8ActivationClip) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 0;
  scale_param.scale_zp_ = 0;
  scale_param.output_zp_ = 0;
  scale_param.output_activation_min_ = 0;
  scale_param.output_activation_max_ = 20;
  std::vector<int8_t> input = {2, 4, 6, 8, 10};
  std::vector<int8_t> scale = {5, 5, 5, 5, 5};
  std::vector<int8_t> output(5, 0);
  DoScaleInt8(input.data(), output.data(), scale.data(), &scale_param, 5);
  std::vector<int8_t> expect = {5, 10, 15, 20, 20};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: DoScaleInt8 非零 zero point, 通过与参考公式对比验证
 * 预期: (in+input_zp)*(scale+scale_zp)/2 + output_zp
 */

/**
 * 场景: 数据长度不是 8 的倍数, 走标量路径
 * 预期: 剩余元素计算正确
 */
TEST_F(HiSparkScaleInt8Test, DoScaleInt8ShortLength) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 0;
  scale_param.scale_zp_ = 0;
  scale_param.output_zp_ = 0;
  scale_param.output_activation_min_ = -128;
  scale_param.output_activation_max_ = 127;
  std::vector<int8_t> input = {2, 4, 6};
  std::vector<int8_t> scale = {5, 5, 5};
  std::vector<int8_t> output(3, 0);
  DoScaleInt8(input.data(), output.data(), scale.data(), &scale_param, 3);
  std::vector<int8_t> expect = {5, 10, 15};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: DoScaleInt8 输出饱和裁剪到 int8 范围
 * 预期: 超过 127 被裁剪, 低于 -128 被裁剪
 */
TEST_F(HiSparkScaleInt8Test, DoScaleInt8Saturate) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 0;
  scale_param.scale_zp_ = 0;
  scale_param.output_zp_ = 40;
  scale_param.output_activation_min_ = -128;
  scale_param.output_activation_max_ = 127;
  std::vector<int8_t> input = {20, -20};
  std::vector<int8_t> scale = {10, 10};
  std::vector<int8_t> output(2, 0);
  DoScaleInt8(input.data(), output.data(), scale.data(), &scale_param, 2);
  ASSERT_EQ(output[0], 127);  // 20*10/2 + 40 = 140 -> 127
  ASSERT_EQ(output[1], -60);  // -20*10/2 + 40 = -60
}

/**
 * 场景: DoScaleWithBiasInt8 带偏置, out = in*scale/2 + bias/2
 * 预期: 与参考公式一致
 */
TEST_F(HiSparkScaleInt8Test, DoScaleWithBiasInt8Basic) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.offset_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.offset_mul_arg_.left_shift_ = 0;
  scale_param.offset_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 0;
  scale_param.scale_zp_ = 0;
  scale_param.offset_zp_ = 0;
  scale_param.output_zp_ = 0;
  scale_param.output_activation_min_ = -128;
  scale_param.output_activation_max_ = 127;
  std::vector<int8_t> input = {2, 4, 6, 8, 10};
  std::vector<int8_t> scale = {5, 5, 5, 5, 5};
  std::vector<int8_t> offset = {2, 2, 2, 2, 2};
  std::vector<int8_t> output(5, 0);
  DoScaleWithBiasInt8(input.data(), output.data(), scale.data(), offset.data(), &scale_param, 5);
  for (int i = 0; i < 5; ++i) {
    const int32_t mul =
      ScaleMulRef(input[i] - scale_param.input_zp_, scale[i] - scale_param.scale_zp_, scale_param.scale_mul_arg_);
    const int32_t bias = ScaleMulRef(offset[i] - scale_param.offset_zp_, 1, scale_param.offset_mul_arg_);
    const int8_t expect = ClipRef(mul + bias + scale_param.output_zp_, scale_param.output_activation_min_,
                                  scale_param.output_activation_max_);
    ASSERT_EQ(output[i], expect) << "position " << i;
  }
}

/**
 * 场景: DoScaleWithBiasInt8 激活裁剪与偏置零点同时生效
 * 预期: 结果限制在 [0, 20] 内
 */
TEST_F(HiSparkScaleInt8Test, DoScaleWithBiasInt8Clip) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.offset_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.offset_mul_arg_.left_shift_ = 0;
  scale_param.offset_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 0;
  scale_param.scale_zp_ = 0;
  scale_param.offset_zp_ = 0;
  scale_param.output_zp_ = 0;
  scale_param.output_activation_min_ = 0;
  scale_param.output_activation_max_ = 20;
  std::vector<int8_t> input = {2, 4, 6, 8, 10};
  std::vector<int8_t> scale = {5, 5, 5, 5, 5};
  std::vector<int8_t> offset = {10, 10, 10, 10, 10};
  std::vector<int8_t> output(5, 0);
  DoScaleWithBiasInt8(input.data(), output.data(), scale.data(), offset.data(), &scale_param, 5);
  // in*scale/2 + offset/2: {5,10,15,20,25} + 5 = {10,15,20,25,30} -> clip 20
  std::vector<int8_t> expect = {10, 15, 20, 20, 20};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

TEST_F(HiSparkScaleInt8Test, DoScaleInt8WithZeroPoints) {
  ScaleQuantParameter scale_param = {};
  scale_param.scale_mul_arg_.multiplier_ = kHalfMultiplier;
  scale_param.scale_mul_arg_.left_shift_ = 0;
  scale_param.scale_mul_arg_.right_shift_ = 0;
  scale_param.input_zp_ = 2;
  scale_param.scale_zp_ = 1;
  scale_param.output_zp_ = 10;
  scale_param.output_activation_min_ = -128;
  scale_param.output_activation_max_ = 127;
  std::vector<int8_t> input = {2, 4, 6, 8, 10};
  std::vector<int8_t> scale = {5, 5, 5, 5, 5};
  std::vector<int8_t> output(5, 0);
  DoScaleInt8(input.data(), output.data(), scale.data(), &scale_param, 5);
  for (int i = 0; i < 5; ++i) {
    const int32_t mul =
      ScaleMulRef(input[i] - scale_param.input_zp_, scale[i] - scale_param.scale_zp_, scale_param.scale_mul_arg_);
    const int8_t expect =
      ClipRef(mul + scale_param.output_zp_, scale_param.output_activation_min_, scale_param.output_activation_max_);
    ASSERT_EQ(output[i], expect) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
