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
#include "nnacl_c/fp32/dropout_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkDropoutFp32Test : public ::testing::Test {
 public:
  HiSparkDropoutFp32Test() {}
};

namespace {
void CheckDropout(const std::vector<float> &input, float scale) {
  int length = static_cast<int>(input.size());
  std::vector<float> output(length, 0.0f);
  DropoutFp32(input.data(), scale, length, output.data());
  for (int i = 0; i < length; ++i) {
    ASSERT_FLOAT_EQ(output[i], scale * input[i]) << "idx " << i;
  }
}
}  // namespace

TEST_F(HiSparkDropoutFp32Test, DropoutScaleOne) {
  int n = 32;
  std::vector<float> input(n);
  for (int i = 0; i < n; ++i) {
    input[i] = static_cast<float>(i % 9) - 4.0f;
  }
  CheckDropout(input, 1.0f);
}

TEST_F(HiSparkDropoutFp32Test, DropoutKeepProb) {
  int n = 64;
  std::vector<float> input(n);
  for (int i = 0; i < n; ++i) {
    input[i] = static_cast<float>(i) * 0.25f;
  }
  CheckDropout(input, 0.5f);
}

TEST_F(HiSparkDropoutFp32Test, DropoutSmallLength) { CheckDropout({1.5f, -2.0f, 3.25f}, 0.8f); }

TEST_F(HiSparkDropoutFp32Test, DropoutSingleElement) { CheckDropout({7.0f}, 1.0f); }

TEST_F(HiSparkDropoutFp32Test, DropoutZeroScale) {
  int n = 24;
  std::vector<float> input(n);
  for (int i = 0; i < n; ++i) {
    input[i] = static_cast<float>(i);
  }
  CheckDropout(input, 0.0f);
}

TEST_F(HiSparkDropoutFp32Test, DropoutLengthNotMultiple) {
  int n = 95;
  std::vector<float> input(n);
  for (int i = 0; i < n; ++i) {
    input[i] = (static_cast<float>(i) - 47.0f) * 0.1f;
  }
  CheckDropout(input, 1.0f / 0.7f);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
