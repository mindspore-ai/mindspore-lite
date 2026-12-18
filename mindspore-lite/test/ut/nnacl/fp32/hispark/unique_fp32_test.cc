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
#include "nnacl_c/fp32/unique_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkUniqueFp32Test : public ::testing::Test {
 public:
  HiSparkUniqueFp32Test() {}
};

namespace {
std::vector<int32_t> RefUnique(const std::vector<float> &input, std::vector<float> *values) {
  int n = static_cast<int>(input.size());
  std::vector<int32_t> indices(n, 0);
  for (int i = 0; i < n; ++i) {
    int found = -1;
    for (int j = 0; j < static_cast<int>(values->size()); ++j) {
      if ((*values)[j] == input[i]) {
        found = j;
        break;
      }
    }
    if (found < 0) {
      found = static_cast<int>(values->size());
      values->push_back(input[i]);
    }
    indices[i] = found;
  }
  return indices;
}
}  // namespace

TEST_F(HiSparkUniqueFp32Test, UniqueFloatBasic) {
  std::vector<float> input = {1.0f, 2.0f, 1.0f, 3.0f, 2.0f, 4.0f};
  std::vector<float> output0(6, 0.0f);
  int32_t output0_len = 0;
  std::vector<int32_t> output1(6, 0);
  Unique(input.data(), 6, output0.data(), &output0_len, output1.data());
  std::vector<float> ref_values;
  std::vector<int32_t> ref_indices = RefUnique(input, &ref_values);
  ASSERT_EQ(output0_len, static_cast<int32_t>(ref_values.size()));
  for (int i = 0; i < output0_len; ++i) {
    ASSERT_FLOAT_EQ(output0[i], ref_values[i]) << "value idx " << i;
  }
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(output1[i], ref_indices[i]) << "idx " << i;
  }
}

TEST_F(HiSparkUniqueFp32Test, UniqueFloatAllSame) {
  std::vector<float> input = {5.0f, 5.0f, 5.0f};
  std::vector<float> output0(3, 0.0f);
  int32_t output0_len = 0;
  std::vector<int32_t> output1(3, 0);
  Unique(input.data(), 3, output0.data(), &output0_len, output1.data());
  ASSERT_EQ(output0_len, 1);
  ASSERT_FLOAT_EQ(output0[0], 5.0f);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output1[i], 0);
  }
}

TEST_F(HiSparkUniqueFp32Test, UniqueFloatAllDistinct) {
  std::vector<float> input = {1.5f, -2.0f, 0.0f, 3.25f};
  std::vector<float> output0(4, 0.0f);
  int32_t output0_len = 0;
  std::vector<int32_t> output1(4, 0);
  Unique(input.data(), 4, output0.data(), &output0_len, output1.data());
  ASSERT_EQ(output0_len, 4);
  for (int i = 0; i < 4; ++i) {
    ASSERT_FLOAT_EQ(output0[i], input[i]);
    ASSERT_EQ(output1[i], i);
  }
}

TEST_F(HiSparkUniqueFp32Test, UniqueFloatSingleElement) {
  std::vector<float> input = {42.0f};
  std::vector<float> output0(1, 0.0f);
  int32_t output0_len = 0;
  std::vector<int32_t> output1(1, 0);
  Unique(input.data(), 1, output0.data(), &output0_len, output1.data());
  ASSERT_EQ(output0_len, 1);
  ASSERT_FLOAT_EQ(output0[0], 42.0f);
  ASSERT_EQ(output1[0], 0);
}

TEST_F(HiSparkUniqueFp32Test, UniqueIntBasic) {
  std::vector<int32_t> input = {3, 1, 3, 2, 1, 0};
  std::vector<int32_t> output0(6, 0);
  int32_t output0_len = 0;
  std::vector<int32_t> output1(6, 0);
  UniqueInt(input.data(), 6, output0.data(), &output0_len, output1.data());
  ASSERT_EQ(output0_len, 4);
  ASSERT_EQ(output0[0], 3);
  ASSERT_EQ(output0[1], 1);
  ASSERT_EQ(output0[2], 2);
  ASSERT_EQ(output0[3], 0);
  const int32_t expect_idx[] = {0, 1, 0, 2, 1, 3};
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(output1[i], expect_idx[i]) << "idx " << i;
  }
}

TEST_F(HiSparkUniqueFp32Test, UniqueIntNegative) {
  std::vector<int32_t> input = {-1, -1, -2, 0, -2};
  std::vector<int32_t> output0(5, 0);
  int32_t output0_len = 0;
  std::vector<int32_t> output1(5, 0);
  UniqueInt(input.data(), 5, output0.data(), &output0_len, output1.data());
  ASSERT_EQ(output0_len, 3);
  ASSERT_EQ(output0[0], -1);
  ASSERT_EQ(output0[1], -2);
  ASSERT_EQ(output0[2], 0);
  const int32_t expect_idx[] = {0, 0, 1, 2, 1};
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(output1[i], expect_idx[i]) << "idx " << i;
  }
}

TEST_F(HiSparkUniqueFp32Test, UniqueIntEmpty) {
  int32_t output0_len = 0;
  std::vector<int32_t> output0(1, 0);
  std::vector<int32_t> output1(1, 0);
  UniqueInt(nullptr, 0, output0.data(), &output0_len, output1.data());
  ASSERT_EQ(output0_len, 0);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
