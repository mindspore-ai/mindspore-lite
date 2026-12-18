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
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8_grad/div_grad_int8.h"

namespace mindspore::lite {
namespace {

void ExpectNear(const std::vector<float> &actual, const std::vector<float> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_NEAR(actual[i], expected[i], 1e-5f) << "index=" << i;
  }
}

TEST(DivGradInt8Test, SameShape) {
  const int32_t shape[] = {2, 2};
  const int8_t input0[] = {5, -3, 7, 2};
  const int8_t input1[] = {4, 2, -5, 3};
  const float dy[] = {1.0f, -2.0f, 0.5f, 3.0f};
  std::vector<float> dx0(4, 0.0f);
  std::vector<float> dx1(4, 0.0f);
  ASSERT_EQ(DivGradInt8(dy, input0, input1, dx0.data(), dx1.data(), shape, shape, shape, 2, 0.2f, 0.5f, 0.25f, 0, 0),
            NNACL_OK);
  std::vector<float> expected0;
  std::vector<float> expected1;
  for (int i = 0; i < 4; ++i) {
    const float x0 = 0.2f * input0[i];
    const float x1 = 0.5f * input1[i];
    expected0.push_back(dy[i] * (0.2f / 0.25f) / x1);
    expected1.push_back(-dy[i] * (0.5f / 0.25f) * x0 / (x1 * x1));
  }
  ExpectNear(dx0, expected0);
  ExpectNear(dx1, expected1);
}

TEST(DivGradInt8Test, BroadcastAndOptionalOutputs) {
  const int32_t input0_shape[] = {1, 2, 1};
  const int32_t input1_shape[] = {1, 2, 3};
  const int32_t output_shape[] = {1, 2, 3};
  const int8_t input0[] = {2, 4};
  const int8_t input1[] = {1, 2, 3, 4, 5, 6};
  const float dy[] = {1, 2, 3, 4, 5, 6};
  std::vector<float> dx0(2, 0.0f);
  ASSERT_EQ(DivGradInt8(dy, input0, input1, dx0.data(), nullptr, input0_shape, input1_shape, output_shape, 3, 0.5f,
                        0.25f, 0.5f, 0, 0),
            NNACL_OK);
  std::vector<float> expected0(2, 0.0f);
  for (int i = 0; i < 6; ++i) {
    const int row = i / 3;
    const float x1 = 0.25f * input1[i];
    expected0[row] += dy[i] / x1;
  }
  ExpectNear(dx0, expected0);
}

TEST(DivGradInt8Test, ZeroDivisorDoesNotWriteOutputs) {
  const int32_t shape[] = {2};
  const int8_t input0[] = {2, 3};
  const int8_t input1[] = {1, 0};
  const float dy[] = {1, 2};
  std::vector<float> dx0(2, 9.0f);
  std::vector<float> dx1(2, 9.0f);
  ASSERT_EQ(DivGradInt8(dy, input0, input1, dx0.data(), dx1.data(), shape, shape, shape, 1, 1.0f, 1.0f, 1.0f, 0, 0),
            NNACL_ERRCODE_DIVISOR_ZERO);
  ExpectNear(dx0, {9.0f, 9.0f});
  ExpectNear(dx1, {9.0f, 9.0f});
}

TEST(DivGradInt8Test, RejectsInvalidArguments) {
  const int32_t shape[] = {1};
  const int8_t input0[] = {2};
  const int8_t input1[] = {1};
  const float dy[] = {1.0f};
  float dx[] = {0.0f};
  ASSERT_EQ(DivGradInt8(dy, input0, input1, nullptr, nullptr, shape, shape, shape, 1, 1.0f, 1.0f, 1.0f, 0, 0),
            NNACL_PARAM_INVALID);
  ASSERT_EQ(DivGradInt8(dy, input0, input1, dx, nullptr, shape, shape, shape, 1, 0.0f, 1.0f, 1.0f, 0, 0),
            NNACL_PARAM_INVALID);
  ASSERT_EQ(DivGradInt8(dy, input0, input1, dx, nullptr, shape, shape, shape, 1, 1.0f, 1.0f, 1.0f, 0, 1),
            NNACL_ERRCODE_DIVISOR_ZERO);
}

}  // namespace
}  // namespace mindspore::lite
