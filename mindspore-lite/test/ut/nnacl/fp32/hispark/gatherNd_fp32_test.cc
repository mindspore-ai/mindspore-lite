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
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/gatherNd_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkGatherNdFp32Test : public ::testing::Test {
 public:
  HiSparkGatherNdFp32Test() {}
};

TEST_F(HiSparkGatherNdFp32Test, GatherNdMultiByteDataType) {
  std::vector<int32_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int32_t> output(6, 0);
  std::vector<int32_t> offsets = {0, 1, 2, 4, 5, 6};
  int ret = GatherNd(input.data(), output.data(), offsets.data(), 1, 6, sizeof(int32_t));
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int32_t> expect = {1, 2, 3, 5, 6, 7};
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkGatherNdFp32Test, GatherNdZeroCount) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f};
  std::vector<float> output(3, 0.0f);
  std::vector<int32_t> offsets = {0};
  int ret = GatherNd(input.data(), output.data(), offsets.data(), 1, 0, sizeof(float));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 0.0f);
}

TEST_F(HiSparkGatherNdFp32Test, GatherNdSingleByteDataType) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> offsets = {0, 3, 5, 7};
  int ret = GatherNd(input.data(), output.data(), offsets.data(), 1, 4, sizeof(int8_t));
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 4, 6, 8};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkGatherNdFp32Test, GatherNdSingleElement) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int32_t> offsets = {0, 1, 2, 6};
  int ret = GatherNd(input.data(), output.data(), offsets.data(), 1, 4, sizeof(float));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 1.0f);
  ASSERT_EQ(output[1], 2.0f);
  ASSERT_EQ(output[2], 3.0f);
  ASSERT_EQ(output[3], 7.0f);
}

TEST_F(HiSparkGatherNdFp32Test, GatherNdMultiElementArea) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
  std::vector<float> output(6, 0.0f);
  std::vector<int32_t> offsets = {0, 5};
  int ret = GatherNd(input.data(), output.data(), offsets.data(), 3, 2, sizeof(float));
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 3.0f, 6.0f, 7.0f, 8.0f};
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkGatherNdFp32Test, GatherNdOffsetsOutOfOrder) {
  std::vector<float> input = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
  std::vector<float> output(5, 0.0f);
  std::vector<int32_t> offsets = {4, 0, 4, 2, 0};
  int ret = GatherNd(input.data(), output.data(), offsets.data(), 1, 5, sizeof(float));
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {50.0f, 10.0f, 50.0f, 30.0f, 10.0f};
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
