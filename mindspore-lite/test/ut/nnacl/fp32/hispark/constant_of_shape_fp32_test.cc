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
#include "nnacl_c/fp32/constant_of_shape_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkConstantOfShapeFp32Test : public ::testing::Test {
 public:
  HiSparkConstantOfShapeFp32Test() {}
};

TEST_F(HiSparkConstantOfShapeFp32Test, Int32FillAll) {
  std::vector<int32_t> output(8, 999);
  int ret = ConstantOfShapeInt32(output.data(), 0, 8, 5);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], 5);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Int32FillPartialRange) {
  std::vector<int32_t> output(10, 0);
  int ret = ConstantOfShapeInt32(output.data(), 2, 6, -3);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 10; ++i) {
    ASSERT_EQ(output[i], (i >= 2 && i < 6) ? -3 : 0);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Int32FillEmptyRange) {
  std::vector<int32_t> output(4, 7);
  int ret = ConstantOfShapeInt32(output.data(), 2, 2, 9);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], 7);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Fp32FillAll) {
  std::vector<float> output(6, 0.0f);
  int ret = ConstantOfShapeFp32(output.data(), 0, 6, 2.5f);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(output[i], 2.5f);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Fp32FillPartialRange) {
  std::vector<float> output(8, 1.0f);
  int ret = ConstantOfShapeFp32(output.data(), 1, 5, -0.5f);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], (i >= 1 && i < 5) ? -0.5f : 1.0f);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Fp32FillSingleElement) {
  std::vector<float> output(4, 3.0f);
  int ret = ConstantOfShapeFp32(output.data(), 3, 4, 0.25f);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 3.0f);
  ASSERT_EQ(output[1], 3.0f);
  ASSERT_EQ(output[2], 3.0f);
  ASSERT_EQ(output[3], 0.25f);
}

TEST_F(HiSparkConstantOfShapeFp32Test, BoolFillAll) {
  bool buf[5] = {false, false, false, false, false};
  int ret = ConstantOfShapeBool(buf, 0, 5, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(buf[i], true);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, BoolFillPartialRange) {
  bool buf[6] = {true, true, true, true, true, true};
  int ret = ConstantOfShapeBool(buf, 1, 4, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 6; ++i) {
    ASSERT_EQ(buf[i], (i >= 1 && i < 4) ? false : true);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Int8FillAll) {
  std::vector<int8_t> output(7, 0);
  int ret = ConstantOfShapeInt8(output.data(), 0, 7, -2);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 7; ++i) {
    ASSERT_EQ(output[i], -2);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Int8FillPartialRange) {
  std::vector<int8_t> output(9, 1);
  int ret = ConstantOfShapeInt8(output.data(), 2, 3, 100);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 9; ++i) {
    ASSERT_EQ(output[i], i == 2 ? 100 : 1);
  }
}

TEST_F(HiSparkConstantOfShapeFp32Test, Int8FillEmptyRange) {
  std::vector<int8_t> output(3, 5);
  int ret = ConstantOfShapeInt8(output.data(), 0, 0, 9);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], 5);
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
