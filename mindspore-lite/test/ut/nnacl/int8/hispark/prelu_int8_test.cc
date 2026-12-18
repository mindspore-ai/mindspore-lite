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
#include "nnacl_c/int8/prelu_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkPReluInt8Test : public ::testing::Test {
 public:
  HiSparkPReluInt8Test() {}

 protected:
  static int8_t RefShare(int8_t q, float in_scale, int32_t in_zp, float out_scale, int32_t out_zp, float slope) {
    float requant_scale = in_scale / out_scale;
    float requant_bias = -in_zp * requant_scale;
    float in_fp = static_cast<float>(q) * requant_scale + requant_bias;
    if (q < in_zp) {
      in_fp *= slope;
    }
    int32_t out_q = static_cast<int32_t>(roundf(in_fp)) + out_zp;
    if (out_q > INT8_MAX) {
      return INT8_MAX;
    }
    if (out_q < INT8_MIN) {
      return INT8_MIN;
    }
    return static_cast<int8_t>(out_q);
  }
};

TEST_F(HiSparkPReluInt8Test, ShareChannelIdentitySlope) {
  std::vector<int8_t> input = {-10, -5, -1, 0, 1, 5, 10};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {1.0f, 0};
  QuantArg out_arg = {1.0f, 0};
  PReluShareChannelInt8(input.data(), output.data(), &in_arg, &out_arg, 1.0f, input.size(), 1, 0);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefShare(input[i], 1.0f, 0, 1.0f, 0, 1.0f)) << "i = " << i;
  }
}

TEST_F(HiSparkPReluInt8Test, ShareChannelSlopeTwice) {
  std::vector<int8_t> input = {-10, -5, -1, 0, 1, 5, 10};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {1.0f, 0};
  QuantArg out_arg = {1.0f, 0};
  PReluShareChannelInt8(input.data(), output.data(), &in_arg, &out_arg, 2.0f, input.size(), 1, 0);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefShare(input[i], 1.0f, 0, 1.0f, 0, 2.0f)) << "i = " << i;
  }
}

TEST_F(HiSparkPReluInt8Test, ShareChannelWithQuant) {
  std::vector<int8_t> input = {-20, -10, 0, 10, 20};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {0.5f, 3};
  QuantArg out_arg = {0.25f, 1};
  PReluShareChannelInt8(input.data(), output.data(), &in_arg, &out_arg, 1.5f, input.size(), 1, 0);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], RefShare(input[i], 0.5f, 3, 0.25f, 1, 1.5f)) << "i = " << i;
  }
}

TEST_F(HiSparkPReluInt8Test, PerChannel) {
  // plane=2, channel=2
  std::vector<int8_t> input = {-10, 5, -10, 5};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {1.0f, 0};
  QuantArg out_arg = {1.0f, 0};
  const float slopes[2] = {2.0f, 0.5f};
  PReluPerChannelInt8(input.data(), output.data(), &in_arg, &out_arg, slopes, 2, 2, 1, 0);
  // For each channel use its own slope when q < 0
  std::vector<int8_t> expect = {-20, 5, -20, 5};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPReluInt8Test, PerChannelMultiThread) {
  std::vector<int8_t> input = {-10, 5, -10, 5, -10, 5};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {1.0f, 0};
  QuantArg out_arg = {1.0f, 0};
  const float slopes[2] = {2.0f, 0.5f};
  // plane=3, channel=2, thread_num=2
  PReluPerChannelInt8(input.data(), output.data(), &in_arg, &out_arg, slopes, 3, 2, 2, 0);
  PReluPerChannelInt8(input.data(), output.data(), &in_arg, &out_arg, slopes, 3, 2, 2, 1);
  std::vector<int8_t> expect = {-20, 5, -20, 5, -20, 5};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPReluInt8Test, BroadcastSlope) {
  // input shape {2,2}, slope shape {1,2} (per-channel)
  std::vector<int8_t> input = {-6, -7, 8, -9};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {1.0f, 0};
  QuantArg out_arg = {1.0f, 0};
  const float slopes[2] = {3.0f, 4.0f};
  const int input_shape[2] = {2, 2};
  const int slope_shape[2] = {1, 2};
  const int slope_strides[2] = {2, 1};
  PReluBroadcastInt8(input.data(), output.data(), &in_arg, &out_arg, slopes, input_shape, slope_shape, slope_strides, 2,
                     4, 1, 0);
  std::vector<int8_t> expect = {-18, -28, 8, -36};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkPReluInt8Test, BroadcastSharedSlope) {
  // slope shape {1,1} broadcasts a single scalar slope
  std::vector<int8_t> input = {-3, -2, 5, -4};
  std::vector<int8_t> output(input.size(), 0);
  QuantArg in_arg = {1.0f, 0};
  QuantArg out_arg = {1.0f, 0};
  const float slopes[1] = {2.5f};
  const int input_shape[2] = {2, 2};
  const int slope_shape[2] = {1, 1};
  const int slope_strides[2] = {1, 1};
  PReluBroadcastInt8(input.data(), output.data(), &in_arg, &out_arg, slopes, input_shape, slope_shape, slope_strides, 2,
                     4, 1, 0);
  std::vector<int8_t> expect = {-8, -5, 5, -10};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
