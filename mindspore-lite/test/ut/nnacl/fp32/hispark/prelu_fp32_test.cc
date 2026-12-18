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
#include "nnacl_c/fp32/prelu_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkPReluFp32Test : public ::testing::Test {
 public:
  HiSparkPReluFp32Test() {}
};

namespace {
std::vector<float> RefPRelu(const std::vector<float> &input, const std::vector<float> &slope, int start, int end,
                            int channel) {
  std::vector<float> out(input.size(), 0.0f);
  for (int i = start; i < end; ++i) {
    for (int c = 0; c < channel; ++c) {
      float x = input[i * channel + c];
      out[i * channel + c] = x > 0 ? x : x * slope[c];
    }
  }
  return out;
}

std::vector<float> RefPReluShare(const std::vector<float> &input, float slope, int start, int end) {
  std::vector<float> out(input.size(), 0.0f);
  for (int i = start; i < end; ++i) {
    out[i] = input[i] > 0 ? input[i] : input[i] * slope;
  }
  return out;
}

std::vector<float> MakeInput(int n, float scale) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) {
    v[i] = (static_cast<float>(i % 5) - 2) * scale;
  }
  return v;
}
}  // namespace

TEST_F(HiSparkPReluFp32Test, PReluFullChannel) {
  constexpr int kChannel = 4;
  constexpr int kNum = 8;
  std::vector<float> input = MakeInput(kNum * kChannel, 0.5f);
  std::vector<float> slope = {0.5f, 0.25f, 1.5f, 0.1f};
  std::vector<float> output(kNum * kChannel, 0.0f);
  PRelu(input.data(), output.data(), slope.data(), 0, kNum, kChannel);
  std::vector<float> ref = RefPRelu(input, slope, 0, kNum, kChannel);
  for (int i = 0; i < kNum * kChannel; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluStartEndRange) {
  constexpr int kChannel = 4;
  constexpr int kNum = 10;
  std::vector<float> input = MakeInput(kNum * kChannel, 0.3f);
  std::vector<float> slope = {2.0f, 1.0f, 0.5f, 3.0f};
  std::vector<float> output(kNum * kChannel, 0.0f);
  PRelu(input.data(), output.data(), slope.data(), 0, kNum, kChannel);
  for (int i = 0; i < kNum * kChannel; ++i) {
    float x = input[i];
    float s = slope[i % kChannel];
    float ref = x > 0 ? x : x * s;
    ASSERT_FLOAT_EQ(output[i], ref) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluShareChannel) {
  constexpr int kNum = 16;
  std::vector<float> input = MakeInput(kNum, 0.4f);
  std::vector<float> output(kNum, 0.0f);
  PReluShareChannel(input.data(), output.data(), 0.3f, 0, kNum);
  std::vector<float> ref = RefPReluShare(input, 0.3f, 0, kNum);
  for (int i = 0; i < kNum; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluShareChannelNegativeSlope) {
  constexpr int kNum = 20;
  std::vector<float> input = MakeInput(kNum, 1.0f);
  std::vector<float> output(kNum, 0.0f);
  PReluShareChannel(input.data(), output.data(), -0.5f, 0, kNum);
  std::vector<float> ref = RefPReluShare(input, -0.5f, 0, kNum);
  for (int i = 0; i < kNum; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluBroadcastSlope) {
  constexpr int kRank = 3;
  constexpr int kElem = 12;
  std::vector<int> input_shape = {2, 3, 2};
  std::vector<int> slope_shape = {2, 1, 2};
  std::vector<int> slope_strides = {2, 2, 1};
  std::vector<float> input = MakeInput(kElem, 0.5f);
  std::vector<float> slope = {0.5f, 0.25f, 1.5f, 0.1f};
  std::vector<float> output(kElem, 0.0f);
  PReluWithBroadcastSlope(input.data(), output.data(), slope.data(), input_shape.data(), slope_shape.data(),
                          slope_strides.data(), kRank, kElem);
  for (int i = 0; i < kElem; ++i) {
    int rem = i;
    int s_off = 0;
    for (int j = kRank - 1; j >= 0; --j) {
      int coord = rem % input_shape[j];
      rem /= input_shape[j];
      if (slope_shape[j] != 1) {
        s_off += coord * slope_strides[j];
      }
    }
    float x = input[i];
    float ref = x > 0 ? x : x * slope[s_off];
    ASSERT_FLOAT_EQ(output[i], ref) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluBroadcastSlopeSingleRow) {
  constexpr int kRank = 1;
  constexpr int kElem = 8;
  std::vector<int> input_shape = {8};
  std::vector<int> slope_shape = {1};
  std::vector<int> slope_strides = {1};
  std::vector<float> input = MakeInput(kElem, 0.6f);
  std::vector<float> slope = {0.2f};
  std::vector<float> output(kElem, 0.0f);
  PReluWithBroadcastSlope(input.data(), output.data(), slope.data(), input_shape.data(), slope_shape.data(),
                          slope_strides.data(), kRank, kElem);
  for (int i = 0; i < kElem; ++i) {
    float x = input[i];
    float ref = x > 0 ? x : x * 0.2f;
    ASSERT_FLOAT_EQ(output[i], ref) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluAllPositive) {
  constexpr int kChannel = 3;
  constexpr int kNum = 4;
  std::vector<float> input(12);
  std::vector<float> slope = {0.1f, 0.2f, 0.3f};
  std::vector<float> output(12, 0.0f);
  for (int i = 0; i < 12; ++i) {
    input[i] = static_cast<float>(i + 1);
  }
  PRelu(input.data(), output.data(), slope.data(), 0, kNum, kChannel);
  for (int i = 0; i < 12; ++i) {
    ASSERT_FLOAT_EQ(output[i], input[i]) << "idx " << i;
  }
}

TEST_F(HiSparkPReluFp32Test, PReluAllNegative) {
  constexpr int kChannel = 3;
  constexpr int kNum = 4;
  std::vector<float> input(12);
  std::vector<float> slope = {2.0f, 3.0f, 4.0f};
  std::vector<float> output(12, 0.0f);
  for (int i = 0; i < 12; ++i) {
    input[i] = -static_cast<float>(i + 1);
  }
  PRelu(input.data(), output.data(), slope.data(), 0, kNum, kChannel);
  for (int i = 0; i < 12; ++i) {
    ASSERT_FLOAT_EQ(output[i], input[i] * slope[i % kChannel]) << "idx " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
