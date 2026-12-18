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
#include "nnacl_c/int8/pooling_int8.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkMaxPoolInt8Test : public ::testing::Test {
 public:
  HiSparkMaxPoolInt8Test() {}
};

enum class PoolPath { Standard, V1, WithQuant, Optimized };

void CheckMaxPool(const PoolingComputeParam &compute, const std::vector<int8_t> &input,
                  const std::vector<int8_t> &expected, int window, int stride, int pad, RoundType round_type,
                  PadType pad_mode, QuantArg quant, PoolPath path = PoolPath::Standard) {
  ASSERT_EQ(input.size(),
            static_cast<size_t>(compute.input_batch_ * compute.input_h_ * compute.input_w_ * compute.input_channel_));
  ASSERT_EQ(expected.size(), static_cast<size_t>(compute.output_batch_ * compute.output_h_ * compute.output_w_ *
                                                 compute.output_channel_));
  PoolingParameter param = {};
  param.op_parameter_.thread_num_ = 1;
  param.pool_mode_ = PoolMode_MaxPool;
  param.round_type_ = round_type;
  param.pad_mode_ = pad_mode;
  param.window_h_ = param.window_w_ = window;
  param.stride_h_ = param.stride_w_ = stride;
  param.pad_u_ = param.pad_d_ = param.pad_l_ = param.pad_r_ = pad;
  QuantArg *quant_args[] = {&quant, &quant};
  std::vector<int8_t> output(expected.size(), 0);
  switch (path) {
    case PoolPath::Standard:
      MaxPoolingInt8(input.data(), output.data(), &param, &compute, quant_args);
      break;
    case PoolPath::V1:
      MaxPoolingInt8V1(input.data(), output.data(), &param, &compute, quant_args);
      break;
    case PoolPath::WithQuant:
      MaxPoolingWithQuantInt8(input.data(), output.data(), &param, &compute, quant_args, 0, 1);
      break;
    case PoolPath::Optimized:
      MaxPoolingOptInt8(input.data(), output.data(), &param, &compute, 0, 1);
      break;
  }
  ASSERT_EQ(output, expected);
  if (quant.scale_ == 0.0f) {
    // Invalid output scales must leave the caller's buffer untouched.
    const std::vector<int8_t> sentinel(expected.size(), -37);
    output = sentinel;
    MaxPoolingInt8(input.data(), output.data(), &param, &compute, quant_args);
    ASSERT_EQ(output, sentinel);
  }
}

TEST_F(HiSparkMaxPoolInt8Test, Batch1) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10, 20}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, Windows2X2) {
  CheckMaxPool({2, 2, 1, 1, 1, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {20}, 2, 2, 0, RoundType_Floor, Pad_valid,
               {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, BatchV1) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10, 20}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {0.1f, -128}, PoolPath::V1);
}

TEST_F(HiSparkMaxPoolInt8Test, MultiThread_1) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10, 20}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {0.1f, -128}, PoolPath::WithQuant);
}

TEST_F(HiSparkMaxPoolInt8Test, MultiThread_2) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10, 20}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {0.1f, -128}, PoolPath::Optimized);
}

TEST_F(HiSparkMaxPoolInt8Test, MultiThread_3) {
  CheckMaxPool({2, 2, 1, 17, 1, 1, 1, 17, 2, 2, -128, 127}, std::vector<int8_t>(68, 20), std::vector<int8_t>(17, 20), 2,
               1, 0, RoundType_Floor, Pad_pad, {0.1f, -128}, PoolPath::WithQuant);
}

TEST_F(HiSparkMaxPoolInt8Test, Batch4) {
  CheckMaxPool({4, 1, 4, 1, 2, 1, 4, 1, 2, 2, -128, 127}, {1, 10, 20, -5, 1, 10, 20, -5, 1, 10, 20, -5, 1, 10, 20, -5},
               {10, 20, 10, 20, 10, 20, 10, 20}, 2, 2, 0, RoundType_Floor, Pad_valid, {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, Batch16) {
  CheckMaxPool({4, 1, 16, 1, 2, 1, 16, 1, 2, 2, -128, 127},
               {1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10,
                20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5,
                1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5, 1,  10, 20, -5},
               {10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20,
                10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20},
               2, 2, 0, RoundType_Floor, Pad_valid, {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, Channel3) {
  CheckMaxPool({4, 1, 1, 3, 3, 1, 1, 3, 2, 2, -128, 127}, {1, 10, 20, -5, 1, 10, 20, -5, 1, 10, 20, -5},
               {1, 10, 20, 20, 20, 1, -128, -128, -128}, 2, 2, 0, RoundType_Floor, Pad_valid, {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, H4W4) {
  CheckMaxPool({4, 4, 1, 1, 2, 2, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5, 1, 10, 20, -5, 1, 10, 20, -5, 1, 10, 20, -5},
               {10, 20, 10, 20}, 2, 2, 0, RoundType_Floor, Pad_valid, {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, WinH6WinW6) {
  CheckMaxPool({4, 1, 1, 1, 1, 1, 1, 1, 6, 6, -128, 127}, {1, 10, 20, -5}, {20}, 6, 2, 0, RoundType_Floor, Pad_valid,
               {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, StrideH3StrideW3) {
  CheckMaxPool({4, 1, 1, 1, 1, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10}, 2, 3, 0, RoundType_Floor, Pad_valid,
               {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, padding) {
  CheckMaxPool({4, 1, 1, 1, 3, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {1, 20, -5}, 2, 2, 1, RoundType_Floor,
               Pad_valid, {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, ceil) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {1, 20}, 2, 2, 1, RoundType_Ceil, Pad_same,
               {0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, Scale0) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {0, 0}, 2, 2, 0, RoundType_Floor, Pad_valid,
               {0, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, ScaleMinus1) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10, 20}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {-0.1f, -128});
}

TEST_F(HiSparkMaxPoolInt8Test, Zp0) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {1, 10, 20, -5}, {10, 20}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {0.1f, 0});
}

TEST_F(HiSparkMaxPoolInt8Test, InputInt8Max) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {127, 127, 127, 127}, {127, 127}, 2, 2, 0, RoundType_Floor,
               Pad_valid, {0.1f, 0});
}

TEST_F(HiSparkMaxPoolInt8Test, InputInt8Min) {
  CheckMaxPool({4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127}, {-128, -128, -128, -128}, {-128, -128}, 2, 2, 0,
               RoundType_Floor, Pad_valid, {0.1f, 0});
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
