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
#include "nnacl_c/int8/gatherNd_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkGatherNdInt8Test : public ::testing::Test {
 public:
  HiSparkGatherNdInt8Test() {}

 protected:
  static int8_t RefElement(int8_t input, double alpha, int z1, int z2) {
    int32_t tmp = static_cast<int32_t>(round(alpha * (input - z1))) + z2;
    tmp = tmp > 127 ? 127 : tmp;
    tmp = tmp < -128 ? -128 : tmp;
    return static_cast<int8_t>(tmp);
  }
};

TEST_F(HiSparkGatherNdInt8Test, BasicGather) {
  // data: [10 elements], area=2 -> 5 groups of 2
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  std::vector<int8_t> output(3 * 2, 0);
  std::vector<int32_t> offsets = {0, 4, 6};
  GatherQuantArg param;
  param.alpha_ = 1.0;
  param.zp_in_ = 0;
  param.zp_out_ = 0;
  int ret = GatherNdInt8(input.data(), output.data(), offsets.data(), 2, 3, param);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 5, 6, 7, 8};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkGatherNdInt8Test, GatherWithRequant) {
  std::vector<int8_t> input = {10, 20, 30, 40, 50};
  std::vector<int8_t> output(2, 0);
  std::vector<int32_t> offsets = {0, 4};
  GatherQuantArg param;
  param.alpha_ = 0.5;
  param.zp_in_ = 10;
  param.zp_out_ = 2;
  int ret = GatherNdInt8(input.data(), output.data(), offsets.data(), 1, 2, param);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {RefElement(10, 0.5, 10, 2), RefElement(50, 0.5, 10, 2)};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkGatherNdInt8Test, GatherClampsToInt8) {
  std::vector<int8_t> input = {-128, 127, 100};
  std::vector<int8_t> output(1, 0);
  std::vector<int32_t> offsets = {1};
  GatherQuantArg param;
  param.alpha_ = 10.0;
  param.zp_in_ = 0;
  param.zp_out_ = 0;
  int ret = GatherNdInt8(input.data(), output.data(), offsets.data(), 1, 1, param);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 127);
}

TEST_F(HiSparkGatherNdInt8Test, GatherZeroCountNoWrite) {
  std::vector<int8_t> input = {1, 2, 3};
  std::vector<int8_t> output(2, -99);
  std::vector<int32_t> offsets;
  GatherQuantArg param;
  param.alpha_ = 1.0;
  param.zp_in_ = 0;
  param.zp_out_ = 0;
  int ret = GatherNdInt8(input.data(), output.data(), offsets.data(), 1, 0, param);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], -99);
  ASSERT_EQ(output[1], -99);
}

TEST_F(HiSparkGatherNdInt8Test, GatherAreaLargerThanOne) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::vector<int8_t> output(2 * 3, 0);
  std::vector<int32_t> offsets = {0, 3};
  GatherQuantArg param;
  param.alpha_ = 1.0;
  param.zp_in_ = 0;
  param.zp_out_ = 0;
  int ret = GatherNdInt8(input.data(), output.data(), offsets.data(), 3, 2, param);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 3, 4, 5, 6};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
