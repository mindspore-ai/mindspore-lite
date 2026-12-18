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
#include "nnacl_c/int8/hsigmoid_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkHardSigmoidInt8Test : public ::testing::Test {
 public:
  HiSparkHardSigmoidInt8Test() {}

 protected:
  // Reference LUT entry: clamp(alpha*(scale*(i-zp)) + beta, 0, 1) rescaled by
  // 1/output_scale, plus output_zp, then clamped to int8 range.
  static int8_t RefLutEntry(float input_scale, int32_t input_zp, float output_scale, int32_t output_zp, float alpha,
                            float beta, int32_t i) {
    float real_input = input_scale * static_cast<float>(i - input_zp);
    float transformed = alpha * real_input + beta;
    transformed = transformed < 0.0f ? 0.0f : (transformed > 1.0f ? 1.0f : transformed);
    float rescaled = roundf(transformed * (1.0f / output_scale));
    int32_t q = static_cast<int32_t>(rescaled + output_zp);
    q = q > INT8_MAX ? INT8_MAX : (q < INT8_MIN ? INT8_MIN : q);
    return static_cast<int8_t>(q);
  }
};

TEST_F(HiSparkHardSigmoidInt8Test, InitLutMatchesReferenceValues) {
  const float in_scale = 0.1f;
  const int32_t in_zp = 0;
  const float out_scale = 0.05f;
  const int32_t out_zp = 3;
  const float alpha = 0.2f;
  const float beta = 0.5f;
  std::vector<int8_t> table(256, 0);
  int ret = HardSigmoidInt8InitLUT(in_scale, in_zp, out_scale, out_zp, alpha, beta, table.data());
  ASSERT_EQ(ret, NNACL_OK) << "InitLUT must succeed";
  // i == in_zp -> transformed == beta == 0.5 -> rescaled 10 -> q = 13
  ASSERT_EQ(table[static_cast<uint8_t>(0)], RefLutEntry(in_scale, in_zp, out_scale, out_zp, alpha, beta, 0));
  ASSERT_EQ(table[static_cast<uint8_t>(0)], 13);
  // Large positive input -> saturated at logits 1.0 -> rescaled 20 -> q = 23.
  ASSERT_EQ(table[static_cast<uint8_t>(127)], RefLutEntry(in_scale, in_zp, out_scale, out_zp, alpha, beta, 127));
  ASSERT_EQ(table[static_cast<uint8_t>(127)], 23);
  // Large negative input -> clamped to 0 -> q = out_zp = 3.
  ASSERT_EQ(table[static_cast<uint8_t>(-128)], RefLutEntry(in_scale, in_zp, out_scale, out_zp, alpha, beta, -128));
  ASSERT_EQ(table[static_cast<uint8_t>(-128)], 3);
  // Whole-table sweep: every entry matches the reference formula.
  for (int32_t i = INT8_MIN; i <= INT8_MAX; ++i) {
    ASSERT_EQ(table[static_cast<uint8_t>(i)], RefLutEntry(in_scale, in_zp, out_scale, out_zp, alpha, beta, i))
      << "i = " << i;
  }
}

TEST_F(HiSparkHardSigmoidInt8Test, InitLutNullTableReturnsError) {
  int ret = HardSigmoidInt8InitLUT(0.1f, 0, 0.1f, 0, 0.2f, 0.5f, nullptr);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkHardSigmoidInt8Test, HardSigmoidLooksUpTable) {
  const float in_scale = 0.1f;
  const float out_scale = 0.05f;
  const int32_t out_zp = 3;
  std::vector<int8_t> table(256, 0);
  (void)HardSigmoidInt8InitLUT(in_scale, 0, out_scale, out_zp, 0.2f, 0.5f, table.data());
  std::vector<int8_t> input = {127, 0, -128, 5, -5};
  std::vector<int8_t> output(input.size(), 0);
  int ret = HardSigmoidInt8(input.data(), static_cast<int>(input.size()), output.data(), table.data());
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], table[static_cast<uint8_t>(input[i])]) << "i = " << i;
  }
}

TEST_F(HiSparkHardSigmoidInt8Test, HardSigmoidNullSourceReturnsError) {
  std::vector<int8_t> table(256, 0);
  std::vector<int8_t> dst(4, 0);
  int ret = HardSigmoidInt8(nullptr, 4, dst.data(), table.data());
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkHardSigmoidInt8Test, HardSigmoidNullDstReturnsError) {
  std::vector<int8_t> table(256, 0);
  std::vector<int8_t> src = {1, 2, 3, 4};
  int ret = HardSigmoidInt8(src.data(), 4, nullptr, table.data());
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkHardSigmoidInt8Test, HardSigmoidNullTableReturnsError) {
  std::vector<int8_t> src = {1, 2, 3, 4};
  std::vector<int8_t> dst(4, 0);
  int ret = HardSigmoidInt8(src.data(), 4, dst.data(), nullptr);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkHardSigmoidInt8Test, HardSigmoidZeroLengthNoCrash) {
  std::vector<int8_t> table(256, 0);
  std::vector<int8_t> src = {1};
  std::vector<int8_t> dst(1, 0);
  int ret = HardSigmoidInt8(src.data(), 0, dst.data(), table.data());
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(dst[0], 0) << "length 0 must not touch dst";
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
