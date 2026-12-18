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
#include <cstring>
#include <vector>
#include "nnacl_c/fp32/reverse_sequence_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReverseSequenceFp32Test : public ::testing::Test {
 public:
  HiSparkReverseSequenceFp32Test() {}
};

TEST_F(HiSparkReverseSequenceFp32Test, ReverseSequence2DInt32FullReverse) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> output(6, 0.0f);
  std::vector<int32_t> seq_length = {3, 2};
  ReverseSequenceParameter param;
  memset(&param, 0, sizeof(param));
  param.seq_axis_ = 1;
  param.batch_axis_ = 0;
  param.ndim_ = 2;
  param.input_shape0_[0] = 2;
  param.input_shape0_[1] = 3;
  param.input_stride_[0] = 3;
  param.input_stride_[1] = 1;
  param.output_stride_[0] = 3;
  param.output_stride_[1] = 1;
  param.outer_count_ = 1;
  param.outer_stride_ = 6;
  param.inner_count_ = 1;
  param.inner_stride_ = 1;
  param.copy_byte_size_ = sizeof(float);
  param.is_seq_length_int32_ = true;
  ReverseSequence(input.data(), seq_length.data(), output.data(), &param);
  std::vector<float> expect_full = {3.0f, 2.0f, 1.0f, 5.0f, 4.0f, 6.0f};
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(output[i], expect_full[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseSequenceFp32Test, ReverseSequence2DInt64) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<float> output(8, 0.0f);
  std::vector<int64_t> seq_length = {3, 4};
  ReverseSequenceParameter param;
  memset(&param, 0, sizeof(param));
  param.seq_axis_ = 1;
  param.batch_axis_ = 0;
  param.ndim_ = 2;
  param.input_shape0_[0] = 2;
  param.input_shape0_[1] = 4;
  param.input_stride_[0] = 4;
  param.input_stride_[1] = 1;
  param.output_stride_[0] = 4;
  param.output_stride_[1] = 1;
  param.outer_count_ = 1;
  param.outer_stride_ = 8;
  param.inner_count_ = 1;
  param.inner_stride_ = 1;
  param.copy_byte_size_ = sizeof(float);
  param.is_seq_length_int32_ = false;
  ReverseSequence(input.data(), seq_length.data(), output.data(), &param);
  std::vector<float> expect = {3.0f, 2.0f, 1.0f, 4.0f, 8.0f, 7.0f, 6.0f, 5.0f};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseSequenceFp32Test, ReverseSequence3DInner) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  std::vector<float> output(12, 0.0f);
  std::vector<int32_t> seq_length = {3, 1};
  ReverseSequenceParameter param;
  memset(&param, 0, sizeof(param));
  param.seq_axis_ = 1;
  param.batch_axis_ = 0;
  param.ndim_ = 3;
  param.input_shape0_[0] = 2;
  param.input_shape0_[1] = 3;
  param.input_shape0_[2] = 2;
  param.input_stride_[0] = 6;
  param.input_stride_[1] = 2;
  param.input_stride_[2] = 1;
  param.output_stride_[0] = 6;
  param.output_stride_[1] = 2;
  param.output_stride_[2] = 1;
  param.outer_count_ = 1;
  param.outer_stride_ = 12;
  param.inner_count_ = 2;
  param.inner_stride_ = 1;
  param.copy_byte_size_ = sizeof(float);
  param.is_seq_length_int32_ = true;
  ReverseSequence(input.data(), seq_length.data(), output.data(), &param);

  auto ref_index = [](int s, int c, int s_seq_len, int seq_axis_size) {
    if (s < s_seq_len) {
      return (s_seq_len - 1 - s) * 2 + c;
    }
    return s * 2 + c;
  };
  for (int s = 0; s < 3; ++s) {
    for (int c = 0; c < 2; ++c) {
      ASSERT_EQ(output[s * 2 + c], input[ref_index(s, c, 3, 3)]) << "batch0 s " << s << " c " << c;
      ASSERT_EQ(output[6 + s * 2 + c], input[6 + ref_index(s, c, 1, 3)]) << "batch1 s " << s << " c " << c;
    }
  }
}

TEST_F(HiSparkReverseSequenceFp32Test, ReverseSequenceSeqLengthExceedsDim) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> output(4, 9.0f);
  std::vector<int32_t> seq_length = {5};
  ReverseSequenceParameter param;
  memset(&param, 0, sizeof(param));
  param.seq_axis_ = 1;
  param.batch_axis_ = 0;
  param.ndim_ = 2;
  param.input_shape0_[0] = 1;
  param.input_shape0_[1] = 4;
  param.input_stride_[0] = 4;
  param.input_stride_[1] = 1;
  param.output_stride_[0] = 4;
  param.output_stride_[1] = 1;
  param.outer_count_ = 1;
  param.outer_stride_ = 4;
  param.inner_count_ = 1;
  param.inner_stride_ = 1;
  param.copy_byte_size_ = sizeof(float);
  param.is_seq_length_int32_ = true;
  ReverseSequence(input.data(), seq_length.data(), output.data(), &param);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], 9.0f);
  }
}

TEST_F(HiSparkReverseSequenceFp32Test, ReverseSequence2DInt32Partial) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<float> output(8, 0.0f);
  std::vector<int32_t> seq_length = {2, 0};
  ReverseSequenceParameter param{};
  param.seq_axis_ = 1;
  param.batch_axis_ = 0;
  param.ndim_ = 2;
  param.input_shape0_[0] = 2;
  param.input_shape0_[1] = 4;
  param.input_stride_[0] = 4;
  param.input_stride_[1] = 1;
  param.output_stride_[0] = 4;
  param.output_stride_[1] = 1;
  param.outer_count_ = 1;
  param.outer_stride_ = 8;
  param.inner_count_ = 1;
  param.inner_stride_ = 4;
  param.copy_byte_size_ = sizeof(float);
  param.is_seq_length_int32_ = true;
  ReverseSequence(input.data(), seq_length.data(), output.data(), &param);
  std::vector<float> expect = {2.0f, 1.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseSequenceFp32Test, ReverseSequenceSeqLengthZero) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int32_t> seq_length = {0};
  ReverseSequenceParameter param{};
  param.seq_axis_ = 1;
  param.batch_axis_ = 0;
  param.ndim_ = 2;
  param.input_shape0_[0] = 1;
  param.input_shape0_[1] = 4;
  param.input_stride_[0] = 4;
  param.input_stride_[1] = 1;
  param.output_stride_[0] = 4;
  param.output_stride_[1] = 1;
  param.outer_count_ = 1;
  param.outer_stride_ = 4;
  param.inner_count_ = 1;
  param.inner_stride_ = 4;
  param.copy_byte_size_ = sizeof(float);
  param.is_seq_length_int32_ = true;
  ReverseSequence(input.data(), seq_length.data(), output.data(), &param);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], input[i]);
  }
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
