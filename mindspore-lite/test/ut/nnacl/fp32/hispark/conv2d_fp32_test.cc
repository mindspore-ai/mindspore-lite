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
#include <vector>
#include <cmath>
#include "nnacl_c/fp32/conv_common_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
// The AVX kernel reads 16 weights and 16 bias values even for a single output channel.
constexpr int kPaddedChannels = C16NUM;
class HiSparkConvFp32Test : public ::testing::Test {
 public:
  HiSparkConvFp32Test() {}
};

// benchmark torch
/* import torch
import torch.nn as nn
input_data = torch.randn(1, 1, 4, 4)
conv_layer = nn.Conv2d(in_channels=1,
                       out_channels=3,
                       kernel_size=3,
                       stride=1,
                       padding=1)

output = conv_layer(input_data)
print("conv2d output:\n", output) */

TEST_F(HiSparkConvFp32Test, Batch1) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 5.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, Batch4) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 4;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 4;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 5.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, Batch16) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 16;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 16;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 5.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, Channel3) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 3;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 13.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, H1024W1024) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 1024;
  conv_param.input_w_ = 1024;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 1023;
  conv_param.output_w_ = 1023;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 5.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, KernelW6KernelH6) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 6;
  conv_param.kernel_w_ = 6;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 12;
  conv_param.input_w_ = 12;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 7;
  conv_param.output_w_ = 7;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 37.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, StrideW2StrideH2) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 2;
  conv_param.stride_w_ = 2;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 4;
  conv_param.input_w_ = 4;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, 5.0f);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, padding) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 1;
  conv_param.pad_d_ = 1;
  conv_param.pad_l_ = 1;
  conv_param.pad_r_ = 1;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 4;
  conv_param.output_w_ = 4;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size);
  // assign input data and packed weight
  input_data.assign(input_size, 1.0f);
  packed_weight.assign(packed_weight_size, 1.0f);
  benchmark = {2.0f, 3.0f, 3.0f, 2.0f, 3.0f, 5.0f, 5.0f, 3.0f, 3.0f, 5.0f, 5.0f, 3.0f, 2.0f, 3.0f, 3.0f, 2.0f};

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = compare_arrays(output_data.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkConvFp32Test, InputInfinity) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, INFINITY);
  // assign input data and packed weight
  input_data.assign(input_size, INFINITY);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  ASSERT_EQ(output_data, benchmark);
}

TEST_F(HiSparkConvFp32Test, InputMinusInfinity) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, -INFINITY);
  // assign input data and packed weight
  input_data.assign(input_size, -INFINITY);
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  ASSERT_EQ(output_data, benchmark);
}

TEST_F(HiSparkConvFp32Test, InputNan) {
  ConvParameter conv_param;
  conv_param = {};
  conv_param.op_parameter_.thread_num_ = 1;
  conv_param.thread_num_ = 1;
  conv_param.kernel_h_ = 2;
  conv_param.kernel_w_ = 2;
  conv_param.stride_h_ = 1;
  conv_param.stride_w_ = 1;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = 0;
  conv_param.pad_d_ = 0;
  conv_param.pad_l_ = 0;
  conv_param.pad_r_ = 0;
  conv_param.group_ = 1;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = 3;
  conv_param.input_w_ = 3;
  conv_param.input_channel_ = 1;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = 2;
  conv_param.output_w_ = 2;
  conv_param.output_channel_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.pad_mode_ = Pad_valid;

  // calculate size of input and pack weight
  int input_size = conv_param.input_batch_ * conv_param.input_h_ * conv_param.input_w_ * conv_param.input_channel_;
  int deep = conv_param.kernel_h_ * conv_param.kernel_w_ * conv_param.input_channel_;
  int packed_input_size = deep * C12NUM * conv_param.input_channel_;  // multiply C12NUM to adapt Matmul12*8 input
  int output_size = conv_param.output_batch_ * conv_param.output_h_ * conv_param.output_w_ * conv_param.output_channel_;
  const int packed_weight_size = kPaddedChannels * deep;

  // initialize input data, pack weight...
  std::vector<float> input_data(input_size, 0.0f);
  std::vector<float> packed_input(packed_input_size, 0.0f);
  std::vector<float> packed_weight(packed_weight_size, 0.0f);
  std::vector<float> bias_data(kPaddedChannels, 1.0f);
  std::vector<float> col_major_input(packed_input_size, 0.0f);
  std::vector<float> output_data(output_size, 0.0f);
  std::vector<float> benchmark(output_size, std::nanf(""));
  // assign input data and packed weight
  input_data.assign(input_size, std::nanf(""));
  packed_weight.assign(packed_weight_size, 1.0f);

  ConvFp32(input_data.data(), packed_input.data(), packed_weight.data(), bias_data.data(), col_major_input.data(),
           output_data.data(), 0, &conv_param);
  bool equality = vectors_are_all_nan(output_data, benchmark);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
