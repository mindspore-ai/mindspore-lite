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
#include "nnacl_c/int8/gelu_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkGeluInt8Test : public ::testing::Test {
 public:
  HiSparkGeluInt8Test() {}

 protected:
  static int8_t RefLutEntry(float in_scale, int32_t in_zp, float out_scale, int32_t out_zp, int32_t i,
                            bool approximate) {
    float x = in_scale * static_cast<float>(i - in_zp);
    float transformed = 0.0f;
    if (approximate) {
      const float x_cubic = x * x * x;
      const float tanh_arg = 0.7978845608f * (x + 0.044715f * x_cubic);
      transformed = 0.5f * x * (1.0f + tanhf(tanh_arg));
    } else {
      transformed = 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
    }
    float rescaled = roundf(transformed * (1.0f / out_scale));
    int32_t q = static_cast<int32_t>(rescaled + out_zp);
    q = q > INT8_MAX ? INT8_MAX : (q < INT8_MIN ? INT8_MIN : q);
    return static_cast<int8_t>(q);
  }

  static GeluQuantArg MakeParam(float in_scale, int32_t in_zp, float out_scale, int32_t out_zp) {
    GeluQuantArg param;
    param.in_args_.scale_ = in_scale;
    param.in_args_.zp_ = in_zp;
    param.out_args_.scale_ = out_scale;
    param.out_args_.zp_ = out_zp;
    param.input_dim_ = 1;
    param.element_num = 256;
    param.thread_num_ = 1;
    return param;
  }
};

TEST_F(HiSparkGeluInt8Test, InitLutExactBranchMatchesReferenceValues) {
  const float in_scale = 0.1f;
  const int32_t in_zp = 0;
  const float out_scale = 0.05f;
  const int32_t out_zp = 3;
  std::vector<int8_t> table(256, 0);
  GeluQuantArg param = MakeParam(in_scale, in_zp, out_scale, out_zp);
  int ret = GeluInt8InitLUT(&param, table.data(), false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int32_t i = INT8_MIN; i <= INT8_MAX; ++i) {
    ASSERT_EQ(table[static_cast<uint8_t>(i)], RefLutEntry(in_scale, in_zp, out_scale, out_zp, i, false)) << "i = " << i;
  }
}

TEST_F(HiSparkGeluInt8Test, InitLutApproximateBranchMatchesReferenceValues) {
  const float in_scale = 0.1f;
  const int32_t in_zp = 0;
  const float out_scale = 0.05f;
  const int32_t out_zp = 3;
  std::vector<int8_t> table(256, 0);
  GeluQuantArg param = MakeParam(in_scale, in_zp, out_scale, out_zp);
  int ret = GeluInt8InitLUT(&param, table.data(), true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int32_t i = INT8_MIN; i <= INT8_MAX; ++i) {
    ASSERT_EQ(table[static_cast<uint8_t>(i)], RefLutEntry(in_scale, in_zp, out_scale, out_zp, i, true)) << "i = " << i;
  }
}

TEST_F(HiSparkGeluInt8Test, InitLutNullTableReturnsError) {
  GeluQuantArg param = MakeParam(0.1f, 0, 0.05f, 3);
  int ret = GeluInt8InitLUT(&param, nullptr, false);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkGeluInt8Test, InitLutNullParamReturnsError) {
  std::vector<int8_t> table(256, 0);
  int ret = GeluInt8InitLUT(nullptr, table.data(), false);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkGeluInt8Test, GeluLooksUpTable) {
  std::vector<int8_t> table(256, 0);
  GeluQuantArg param = MakeParam(0.1f, 0, 0.05f, 3);
  (void)GeluInt8InitLUT(&param, table.data(), true);
  std::vector<int8_t> input = {127, 0, -128, 5, -5, 100, -100};
  std::vector<int8_t> output(input.size(), 0);
  int ret = GeluInt8(input.data(), static_cast<int>(input.size()), output.data(), table.data());
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], table[static_cast<uint8_t>(input[i])]) << "i = " << i;
  }
}

TEST_F(HiSparkGeluInt8Test, GeluNullSourceReturnsError) {
  std::vector<int8_t> table(256, 0);
  std::vector<int8_t> dst(4, 0);
  int ret = GeluInt8(nullptr, 4, dst.data(), table.data());
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkGeluInt8Test, GeluNullDstReturnsError) {
  std::vector<int8_t> table(256, 0);
  std::vector<int8_t> src = {1, 2, 3, 4};
  int ret = GeluInt8(src.data(), 4, nullptr, table.data());
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
