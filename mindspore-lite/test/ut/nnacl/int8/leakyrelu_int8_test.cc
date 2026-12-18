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
#include <algorithm>
#include <array>
#include <cmath>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/leaky_relu_int8.h"

namespace {
TEST(LeakyReluInt8CompatibilityTest, InferenceAndQasUseTheirRespectiveZeroPoints) {
  const LeakyReluQuantArg param = {{0.25f, -8}, {0.125f, 3}, 0.25f, 1, 4, 1};
  const int8_t input[] = {-12, -8, -4, 4};
  const int8_t inference[] = {13, 15, 17, 27};
  const int8_t qas[] = {1, 3, 11, 27};
  int8_t output[4] = {};
  ASSERT_EQ(DoLeakReluInt8(input, output, &param, 0), NNACL_OK);
  for (int i = 0; i < param.element_num; ++i) {
    EXPECT_EQ(output[i], inference[i]);
  }
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(input, output, &param, 0), NNACL_OK);
  for (int i = 0; i < param.element_num; ++i) {
    EXPECT_EQ(output[i], qas[i]);
  }
}

TEST(LeakyReluInt8Test, QuantizedZeroMapsToOutputZeroPoint) {
  LeakyReluQuantArg param = {{0.0156862754f, -128}, {0.0156862754f, -128}, 0.2f, 1, 1, 1};
  const int8_t input = -128;
  int8_t output = 0;
  ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(&input, &output, &param, 0), NNACL_OK);
  EXPECT_EQ(output, -128);
}

TEST(LeakyReluInt8Test, AsymmetricInputsAndThreadTails) {
  constexpr int kCount = 256;
  std::array<int8_t, kCount> inputs{};
  for (int i = 0; i < kCount; ++i) {
    inputs[i] = static_cast<int8_t>(i + INT8_MIN);
  }
  for (int zero_point : {-128, -11, 0, 10, 127}) {
    LeakyReluQuantArg param = {{0.25f, zero_point}, {0.125f, 5}, 0.25f, 1, kCount, 3};
    std::array<int8_t, kCount + 1> outputs{};
    outputs.back() = 42;
    for (int task = 0; task < param.thread_num_; ++task) {
      ASSERT_EQ(DoLeakyReluInt8WithZeroPoint(inputs.data(), outputs.data(), &param, task), NNACL_OK);
    }
    for (int i = 0; i < kCount; ++i) {
      const float input = (inputs[i] - zero_point) * param.in_args_.scale_;
      const float activated = input < 0 ? input * param.slope_ : input;
      const int quantized = static_cast<int>(std::round(activated / param.out_args_.scale_)) + param.out_args_.zp_;
      ASSERT_EQ(outputs[i], std::clamp(quantized, INT8_MIN, INT8_MAX)) << i << " zp=" << zero_point;
    }
    EXPECT_EQ(outputs.back(), 42);
  }
}

TEST(LeakyReluInt8Test, InvalidArgumentsDoNotWrite) {
  LeakyReluQuantArg param = {{0.25f, 10}, {0.25f, 0}, 0.2f, 1, 1, 1};
  int8_t value = 5;
  EXPECT_EQ(DoLeakyReluInt8WithZeroPoint(nullptr, &value, &param, 0), NNACL_NULL_PTR);
  EXPECT_EQ(DoLeakyReluInt8WithZeroPoint(&value, &value, &param, 1), NNACL_PARAM_INVALID);
  param.out_args_.scale_ = 0;
  EXPECT_EQ(DoLeakyReluInt8WithZeroPoint(&value, &value, &param, 0), NNACL_PARAM_INVALID);
  param.out_args_.scale_ = 1;
  param.in_args_.scale_ = 0;
  EXPECT_EQ(DoLeakyReluInt8WithZeroPoint(&value, &value, &param, 0), NNACL_PARAM_INVALID);
  EXPECT_EQ(value, 5);
}
}  // namespace
