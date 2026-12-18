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
#include "nnacl_c/int8/arithmetic_self_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkArithmeticSelfKernelInt8Test : public ::testing::Test {
 public:
  HiSparkArithmeticSelfKernelInt8Test() {}
};

/**
 * 场景: LogicalNot 常规输入, 处理真值/假值
 * 预期: 输出 = round(!(bool)(input*scale+bias))/out_scale + out_zp, 应用激活范围
 */
TEST_F(HiSparkArithmeticSelfKernelInt8Test, LogicalNotFlipsTruthiness) {
  ArithSelfQuantArg para{{0.5f, 0}, {1.0f, 0}, -128, 127};
  std::vector<int8_t> input = {0, 1, -1, 2, -128, 127, 100, -50};
  std::vector<int8_t> output(input.size(), 99);
  int ret = Int8ElementLogicalNot(input.data(), output.data(), static_cast<int>(input.size()), para);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    bool truthy = (input[i] * para.in_args_.scale_ + para.in_args_.zp_ * para.in_args_.scale_) != 0.0f;
    int32_t tmp = static_cast<int32_t>(round((truthy ? 0.0f : 1.0f) / para.out_args_.scale_)) + para.out_args_.zp_;
    int8_t expected = static_cast<int8_t>(tmp > para.output_activation_max_
                                            ? para.output_activation_max_
                                            : (tmp < para.output_activation_min_ ? para.output_activation_min_ : tmp));
    ASSERT_EQ(output[i], expected) << "position " << i;
  }
}

/**
 * 场景: LogicalNot 所有输入为 0 (假值)
 * 预期: 全部输出为量化 true 值
 */

/**
 * 场景: LogicalNot 激活范围裁剪
 * 预期: 输出被限制在 [activation_min, activation_max]
 */

/**
 * 场景: Reciprocal 常规输入 (非零)
 * 预期: 输出 = round(1/(input*scale+bias)/out_scale) + out_zp, 应用激活范围
 */
TEST_F(HiSparkArithmeticSelfKernelInt8Test, ReciprocalComputesInverse) {
  ArithSelfQuantArg para{{1.0f, 0}, {1.0f, -128}, -128, 127};
  std::vector<int8_t> input = {1, 2, 4, -2, -4, 10};
  std::vector<int8_t> output(input.size(), 99);
  int ret = Int8ElementReciprocal(input.data(), output.data(), static_cast<int>(input.size()), para);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    float input_f32 = static_cast<float>(input[i]) * para.in_args_.scale_ +
                      static_cast<float>(para.in_args_.zp_) * para.in_args_.scale_;
    int32_t tmp = static_cast<int32_t>(round(1.0f / (input_f32 * para.out_args_.scale_))) + para.out_args_.zp_;
    int8_t expected = static_cast<int8_t>(tmp > para.output_activation_max_
                                            ? para.output_activation_max_
                                            : (tmp < para.output_activation_min_ ? para.output_activation_min_ : tmp));
    ASSERT_EQ(output[i], expected) << "position " << i;
  }
}

/**
 * 场景: Reciprocal 输入接近 0 (触发 FLT_EPSILON 检查)
 * 预期: 返回 NNACL_ERR
 */
TEST_F(HiSparkArithmeticSelfKernelInt8Test, ReciprocalNearZeroReturnsError) {
  ArithSelfQuantArg para{{1.0f, 0}, {1.0f, 0}, -128, 127};
  std::vector<int8_t> input = {0};
  std::vector<int8_t> output(1, 99);
  int ret = Int8ElementReciprocal(input.data(), output.data(), 1, para);
  ASSERT_EQ(ret, NNACL_ERR);
}

/**
 * 场景: element_size=0
 * 预期: 不写输出, 返回 NNACL_OK
 */
TEST_F(HiSparkArithmeticSelfKernelInt8Test, LogicalNotZeroElements) {
  ArithSelfQuantArg para{{1.0f, 0}, {1.0f, 0}, -128, 127};
  std::vector<int8_t> input = {1};
  std::vector<int8_t> output(1, -7);
  int ret = Int8ElementLogicalNot(input.data(), output.data(), 0, para);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], -7);
}

TEST_F(HiSparkArithmeticSelfKernelInt8Test, LogicalNotAllFalseYieldsTrue) {
  ArithSelfQuantArg para{{1.0f, 0}, {1.0f, 0}, -128, 127};
  std::vector<int8_t> input = {0, 0, 0};
  std::vector<int8_t> output(3, 99);
  int ret = Int8ElementLogicalNot(input.data(), output.data(), 3, para);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], 1) << "position " << i;
  }
}

TEST_F(HiSparkArithmeticSelfKernelInt8Test, LogicalNotClampsActivation) {
  ArithSelfQuantArg para{{1.0f, 0}, {0.25f, 0}, -2, 2};
  std::vector<int8_t> input = {0, 5};
  std::vector<int8_t> output(2, 99);
  int ret = Int8ElementLogicalNot(input.data(), output.data(), 2, para);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 2);
  ASSERT_EQ(output[1], 0);
}

TEST_F(HiSparkArithmeticSelfKernelInt8Test, ReciprocalClampsActivation) {
  ArithSelfQuantArg para{{1.0f, 0}, {0.125f, 0}, -5, 5};
  std::vector<int8_t> input = {1, -1};
  std::vector<int8_t> output(2, 99);
  int ret = Int8ElementReciprocal(input.data(), output.data(), 2, para);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 5);
  ASSERT_EQ(output[1], -5);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
