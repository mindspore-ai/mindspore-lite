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
#include "nnacl_c/int8/fill_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkFillInt8Test : public ::testing::Test {
 public:
  HiSparkFillInt8Test() {}

 protected:
  // Computes the expected fill value exactly as FillInt8 does:
  // round(input - in_zp) * (in_scale/out_scale) + out_zp, then clamp to int8.
  static int8_t ExpectedFillValue(const FillQuantArg &quant, int8_t input) {
    float ratio = quant.in_scale_ / quant.out_scale_;
    int32_t val = static_cast<int32_t>(lrintf(static_cast<float>(input - quant.in_zp_) * ratio)) + quant.out_zp_;
    return static_cast<int8_t>(val > INT8_MAX ? INT8_MAX : (val < INT8_MIN ? INT8_MIN : val));
  }
};

TEST_F(HiSparkFillInt8Test, FillBasicValues) {
  FillQuantArg quant{0.1f, 0, 0.05f, 0};
  std::vector<int8_t> output(8, 0);
  int8_t input = 10;
  FillInt8(output.data(), static_cast<int>(output.size()), &input, &quant);
  int8_t expected = ExpectedFillValue(quant, input);
  ASSERT_EQ(expected, 20);  // lrintf(10 * 2.0) = 20
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expected) << "position " << i;
  }
}

TEST_F(HiSparkFillInt8Test, FillWithZeroPointShift) {
  FillQuantArg quant{0.1f, -3, 0.05f, 7};
  std::vector<int8_t> output(4, 0);
  int8_t input = 5;
  FillInt8(output.data(), static_cast<int>(output.size()), &input, &quant);
  int8_t expected = ExpectedFillValue(quant, input);
  ASSERT_EQ(expected, 23);  // lrintf((5+3)*2)+7 = 23
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expected);
  }
}

TEST_F(HiSparkFillInt8Test, FillClampsAtInt8Max) {
  FillQuantArg quant{1.0f, 0, 0.01f, 0};
  std::vector<int8_t> output(3, 0);
  int8_t input = 127;
  FillInt8(output.data(), static_cast<int>(output.size()), &input, &quant);
  ASSERT_EQ(ExpectedFillValue(quant, input), INT8_MAX);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], INT8_MAX);
  }
}

TEST_F(HiSparkFillInt8Test, FillClampsAtInt8Min) {
  FillQuantArg quant{1.0f, 0, 0.01f, 0};
  std::vector<int8_t> output(2, 0);
  int8_t input = -128;
  FillInt8(output.data(), static_cast<int>(output.size()), &input, &quant);
  ASSERT_EQ(ExpectedFillValue(quant, input), INT8_MIN);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], INT8_MIN);
  }
}

TEST_F(HiSparkFillInt8Test, FillSizeZeroLeavesOutputUntouched) {
  FillQuantArg quant{0.1f, 0, 0.05f, 0};
  std::vector<int8_t> output(3, -7);
  int8_t input = 10;
  FillInt8(output.data(), 0, &input, &quant);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -7) << "size 0 must not touch output";
  }
}

TEST_F(HiSparkFillInt8Test, FillNonPositiveOutScaleLeavesOutputUntouched) {
  FillQuantArg quant{0.1f, 0, 0.0f, 0};
  std::vector<int8_t> output(3, -7);
  int8_t input = 10;
  FillInt8(output.data(), static_cast<int>(output.size()), &input, &quant);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -7) << "out_scale <= 0 must early-return";
  }
}

TEST_F(HiSparkFillInt8Test, FillNullInputLeavesOutputUntouched) {
  FillQuantArg quant{0.1f, 0, 0.05f, 0};
  std::vector<int8_t> output(3, -7);
  FillInt8(output.data(), static_cast<int>(output.size()), nullptr, &quant);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -7) << "null input must early-return";
  }
}

TEST_F(HiSparkFillInt8Test, FillNullOutputDoesNotCrash) {
  FillQuantArg quant{0.1f, 0, 0.05f, 0};
  int8_t input = 10;
  FillInt8(nullptr, 8, &input, &quant);  // no observable state; must not crash
}

TEST_F(HiSparkFillInt8Test, FillNullQuantLeavesOutputUntouched) {
  std::vector<int8_t> output(3, -7);
  int8_t input = 10;
  FillInt8(output.data(), static_cast<int>(output.size()), &input, nullptr);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -7) << "null quant must early-return";
  }
}

TEST_F(HiSparkFillInt8Test, FillSingleElementSizeOne) {
  FillQuantArg quant{0.5f, 1, 0.25f, -2};
  std::vector<int8_t> output(1, 99);
  int8_t input = 7;
  FillInt8(output.data(), 1, &input, &quant);
  int8_t expected = ExpectedFillValue(quant, input);
  ASSERT_EQ(expected, 10);  // lrintf((7-1)*2)-2 = 10
  ASSERT_EQ(output[0], expected);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
