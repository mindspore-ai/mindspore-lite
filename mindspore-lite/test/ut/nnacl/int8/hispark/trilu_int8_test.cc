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
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/trilu_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkTriluInt8Test : public ::testing::Test {
 public:
  HiSparkTriluInt8Test() {}

 protected:
  static int8_t RefElement(int32_t input, float ratio, int in_zp, int out_zp) {
    int32_t q = static_cast<int32_t>(roundf(ratio * (static_cast<float>(input) - in_zp))) + out_zp;
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    return static_cast<int8_t>(q);
  }
};

TEST_F(HiSparkTriluInt8Test, TriuDefaultDiagonal) {
  // height=3, width=3, diagonal=0, num=1
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int8_t> output(9, 0);
  float in_scale = 1.0f;
  float out_scale = 1.0f;
  int ret = TriuInt8(input.data(), 3, 3, 0, output.data(), 1, in_scale, 0, out_scale, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 3, 0, 5, 6, 0, 0, 9};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkTriluInt8Test, TriuNegativeDiagonal) {
  // diagonal=-1 keeps one more lower element
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int8_t> output(9, 0);
  int ret = TriuInt8(input.data(), 3, 3, -1, output.data(), 1, 1.0f, 0, 1.0f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 3, 4, 5, 6, 0, 8, 9};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkTriluInt8Test, TrilDefaultDiagonal) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int8_t> output(9, 0);
  int ret = TrilInt8(input.data(), 3, 3, 0, output.data(), 1, 1.0f, 0, 1.0f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 0, 0, 4, 5, 0, 7, 8, 9};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkTriluInt8Test, TrilPositiveDiagonal) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int8_t> output(9, 0);
  int ret = TrilInt8(input.data(), 3, 3, 1, output.data(), 1, 1.0f, 0, 1.0f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 0, 4, 5, 6, 7, 8, 9};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkTriluInt8Test, TriuWithInZp) {
  std::vector<int8_t> input = {10, 20, 30, 40};
  std::vector<int8_t> output(4, 0);
  // ratio = 1/2 = 0.5, in_zp=5 -> (x-5)*0.5 + 0
  int ret = TriuInt8(input.data(), 2, 2, 0, output.data(), 1, 1.0f, 5, 2.0f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {3, 8, 0, 18};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkTriluInt8Test, TriuClampToInt8Range) {
  std::vector<int8_t> input = {120, 121, 122, 123};
  std::vector<int8_t> output(4, 0);
  // large ratio saturates
  int ret = TriuInt8(input.data(), 2, 2, 0, output.data(), 1, 1.0f, 0, 0.5f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_GE(static_cast<int32_t>(output[i]), -128);
    ASSERT_LE(static_cast<int32_t>(output[i]), 127);
  }
}

TEST_F(HiSparkTriluInt8Test, NullInputReturnsError) {
  std::vector<int8_t> output(4, 0);
  int ret = TriuInt8(nullptr, 2, 2, 0, output.data(), 1, 1.0f, 0, 1.0f, 0);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkTriluInt8Test, InvalidDimsReturnsError) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  int ret = TrilInt8(input.data(), 0, 2, 0, output.data(), 1, 1.0f, 0, 1.0f, 0);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkTriluInt8Test, NonSquareMatrix) {
  // height=2, width=3 (non-square), triu keeps h+diagonal <= w
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int8_t> output(6, 0);
  int ret = TriuInt8(input.data(), 2, 3, 0, output.data(), 1, 1.0f, 0, 1.0f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 3, 0, 5, 6};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkTriluInt8Test, MultiPlaneWithRequant) {
  std::vector<int8_t> input = {10, 20, 30, 40, 50, 60, 70, 80};
  std::vector<int8_t> output(8, 0);
  int ret = TriuInt8(input.data(), 2, 2, 0, output.data(), 2, 1.0f, 0, 2.0f, 0);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {5, 10, 0, 20, 25, 30, 0, 40};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
