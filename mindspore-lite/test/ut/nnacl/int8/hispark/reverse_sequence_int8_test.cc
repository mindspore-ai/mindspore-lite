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
#include <vector>
#include <cstdint>
#include "nnacl_c/base/reverse_sequence_base.h"
#include "nnacl_c/reverse_sequence_parameter.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkReverseSequenceInt8Test : public ::testing::Test {
 public:
  HiSparkReverseSequenceInt8Test() {}

  void InitBasicParameter(ReverseSequenceParameter *para, bool is_int32) {
    *para = {};
    para->seq_axis_ = 0;
    para->batch_axis_ = 1;
    para->input_shape0_[0] = 2;
    para->input_shape0_[1] = 3;
    para->input_stride_[0] = 1;
    para->input_stride_[1] = 2;
    para->output_stride_[0] = 1;
    para->output_stride_[1] = 2;
    para->ndim_ = 2;
    para->outer_count_ = 1;
    para->outer_stride_ = 6;
    para->inner_count_ = 1;
    para->inner_stride_ = 1;
    para->copy_byte_size_ = 1;
    para->total_data_size_ = 6;
    para->is_seq_length_int32_ = is_int32;
  }
};

TEST_F(HiSparkReverseSequenceInt8Test, ReverseSequenceInt32Basic) {
  ReverseSequenceParameter para;
  InitBasicParameter(&para, true);
  std::vector<int32_t> seq_length = {2, 1, 0};
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int8_t> output(6, 99);
  ReverseSequenceQuantArg quant_arg;
  quant_arg.alpha_ = 1.0;
  quant_arg.zp_in_ = 0;
  quant_arg.zp_out_ = 0;
  ReverseSequenceInt8(input.data(), seq_length.data(), output.data(), &para, &quant_arg);
  std::vector<int8_t> expect = {2, 1, 3, 4, 0, 0};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

TEST_F(HiSparkReverseSequenceInt8Test, ReverseSequenceInt32WithQuant) {
  ReverseSequenceParameter para;
  InitBasicParameter(&para, true);
  std::vector<int32_t> seq_length = {2, 1, 0};
  std::vector<int8_t> input = {6, 4, 2, -2, -4, 0};
  std::vector<int8_t> output(6, 99);
  ReverseSequenceQuantArg quant_arg;
  quant_arg.alpha_ = 0.5;
  quant_arg.zp_in_ = -10;
  quant_arg.zp_out_ = 0;
  ReverseSequenceInt8(input.data(), seq_length.data(), output.data(), &para, &quant_arg);
  std::vector<int8_t> expect = {7, 8, 6, 4, 0, 0};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

TEST_F(HiSparkReverseSequenceInt8Test, ReverseSequenceInt64SeqLength) {
  ReverseSequenceParameter para;
  InitBasicParameter(&para, false);
  std::vector<int64_t> seq_length = {2, 1, 0};
  std::vector<int8_t> input = {10, 20, 30, 40, 50, 60};
  std::vector<int8_t> output(6, 99);
  ReverseSequenceQuantArg quant_arg;
  quant_arg.alpha_ = 1.0;
  quant_arg.zp_in_ = 0;
  quant_arg.zp_out_ = 0;
  ReverseSequenceInt8(input.data(), seq_length.data(), output.data(), &para, &quant_arg);
  std::vector<int8_t> expect = {20, 10, 30, 40, 0, 0};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

TEST_F(HiSparkReverseSequenceInt8Test, ReverseSequenceMultipleOuter) {
  ReverseSequenceParameter para;
  para = {};
  para.seq_axis_ = 0;
  para.batch_axis_ = 1;
  para.input_shape0_[0] = 2;
  para.input_shape0_[1] = 2;
  para.input_stride_[0] = 1;
  para.input_stride_[1] = 2;
  para.output_stride_[0] = 1;
  para.output_stride_[1] = 2;
  para.ndim_ = 2;
  para.outer_count_ = 2;
  para.outer_stride_ = 4;
  para.inner_count_ = 1;
  para.inner_stride_ = 1;
  para.copy_byte_size_ = 1;
  para.total_data_size_ = 8;
  para.is_seq_length_int32_ = true;
  std::vector<int32_t> seq_length = {2, 1};
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int8_t> output(8, 99);
  ReverseSequenceQuantArg quant_arg;
  quant_arg.alpha_ = 1.0;
  quant_arg.zp_in_ = 0;
  quant_arg.zp_out_ = 0;
  ReverseSequenceInt8(input.data(), seq_length.data(), output.data(), &para, &quant_arg);
  std::vector<int8_t> expect = {2, 1, 3, 4, 6, 5, 7, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

TEST_F(HiSparkReverseSequenceInt8Test, ReverseSequenceSaturate) {
  ReverseSequenceParameter para;
  InitBasicParameter(&para, true);
  std::vector<int32_t> seq_length = {2, 1, 0};
  std::vector<int8_t> input = {127, -128, 10, 10, 10, 10};
  std::vector<int8_t> output(6, 99);
  ReverseSequenceQuantArg quant_arg;
  quant_arg.alpha_ = 10.0;
  quant_arg.zp_in_ = -100;
  quant_arg.zp_out_ = 0;
  ReverseSequenceInt8(input.data(), seq_length.data(), output.data(), &para, &quant_arg);
  ASSERT_EQ(output[0], -128);  // round(10*(-128+100)) = -280 -> saturate
  ASSERT_EQ(output[1], 127);   // round(10*(127+100)) = 2270 -> saturate
  ASSERT_EQ(output[2], 127);   // round(10*(10+100)) = 1100 -> saturate
  ASSERT_EQ(output[3], 127);   // round(10*(10+100)) = 1100 -> saturate
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
