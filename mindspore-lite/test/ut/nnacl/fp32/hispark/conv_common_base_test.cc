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
#include <iostream>
#include <cmath>
#include <vector>
#include "nnacl_c/conv_parameter.h"
extern "C" {
#include "nnacl_c/base/conv_common_base.h"
}
#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkConvCommonBaseTest : public ::testing::Test {
 public:
  HiSparkConvCommonBaseTest() {}
};

// compare precision

// each TEST_F represents a testcase; secode parameter is testcase name, which needs to be unique
// CheckWinogradInputOutputUnit-condition1
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_01) {
  const int input_unit = 5;
  const int output_unint = 5;
  bool result = CheckWinogradInputOutputUnit(input_unit, output_unint);
  ASSERT_EQ(result, false);
}

// CheckWinogradInputOutputUnit-condition2
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_02) {
  const int input_unit = 4;
  const int output_unint = 5;
  bool result = CheckWinogradInputOutputUnit(input_unit, output_unint);
  ASSERT_EQ(result, false);
}

// CheckWinogradInputOutputUnit-condition3
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_03) {
  const int input_unit = 4;
  const int output_unint = 3;
  bool result = CheckWinogradInputOutputUnit(input_unit, output_unint);
  ASSERT_EQ(result, true);
}

// CheckWinogradInputOutputUnit-condition3
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_04) {
  const int input_unit = 4;
  const int output_unint = 3;
  bool result = CheckWinogradInputOutputUnit(input_unit, output_unint);
  ASSERT_EQ(result, true);
}

// CheckAvxUseSW1x1Conv-condition1
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_05) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->pad_d_ = conv_param->pad_l_ = 0;
  conv_param->pad_r_ = conv_param->pad_u_ = 0;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  bool result = CheckAvxUseSW1x1Conv(const_cast<const ConvParameter *>(conv_param));
  ASSERT_EQ(result, true);
  delete conv_param;
}

// CheckAvxUseSW1x1Conv-condition2
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_06) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->pad_d_ = conv_param->pad_l_ = 0;
  conv_param->pad_r_ = conv_param->pad_u_ = 2;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  bool result = CheckAvxUseSW1x1Conv(const_cast<const ConvParameter *>(conv_param));
  ASSERT_EQ(result, false);
  delete conv_param;
}

// CheckAvxUseSWConv-condition1
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_07) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  const int thread_nr = 10;
  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->pad_d_ = conv_param->pad_l_ = 0;
  conv_param->pad_r_ = conv_param->pad_u_ = 0;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_w_ = 3;
  conv_param->input_h_ = 4;
  bool result = CheckAvxUseSWConv(const_cast<const ConvParameter *>(conv_param), thread_nr);
  ASSERT_EQ(result, true);
  delete conv_param;
}

// CheckAvxUseSWConv-condition2
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_08) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  const int thread_nr = 10;
  conv_param->kernel_h_ = 1;
  conv_param->kernel_w_ = 130;
  conv_param->pad_d_ = conv_param->pad_l_ = 0;
  conv_param->pad_r_ = conv_param->pad_u_ = 0;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_w_ = 3;
  conv_param->input_h_ = 4;
  bool result = CheckAvxUseSWConv(const_cast<const ConvParameter *>(conv_param), thread_nr);
  ASSERT_EQ(result, false);
  delete conv_param;
}

// CheckAvxUseSWConv-condition3
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_09) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  const int thread_nr = 2;
  conv_param->kernel_h_ = conv_param->kernel_w_ = 2;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_w_ = 3;
  conv_param->input_h_ = 4;
  conv_param->input_channel_ = 2;
  conv_param->op_parameter_.thread_num_ = 1;
  bool result = CheckAvxUseSWConv(const_cast<const ConvParameter *>(conv_param), thread_nr);
  ASSERT_EQ(result, true);
  delete conv_param;
}

// CheckAvxUseSWConv-condition4
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_10) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  const int thread_nr = 10;
  conv_param->kernel_h_ = conv_param->kernel_w_ = 2;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_w_ = 3;
  conv_param->input_h_ = 4;
  conv_param->input_channel_ = 2;
  conv_param->op_parameter_.thread_num_ = 1;
  bool result = CheckAvxUseSWConv(const_cast<const ConvParameter *>(conv_param), thread_nr);
  ASSERT_EQ(result, false);
  delete conv_param;
}

// CheckAvxUseSWConv-condition4
TEST_F(HiSparkConvCommonBaseTest, ConvCommonBase_11) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  int output_unit = 0;
  conv_param->kernel_h_ = conv_param->kernel_w_ = 3;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_channel_ = 3;
  conv_param->output_channel_ = 6;
  conv_param->output_h_ = conv_param->output_w_ = 8;
  conv_param->op_parameter_.thread_num_ = 1;
  bool result = CheckIfUseWinograd(&output_unit, const_cast<const ConvParameter *>(conv_param));
  ASSERT_EQ(result, true);
  delete conv_param;
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
