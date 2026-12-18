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
#include "nnacl_c/int8/swish_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSwishInt8Test : public ::testing::Test {
 public:
  HiSparkSwishInt8Test() {}

 protected:
  static int8_t RefLutEntry(float in_scale, int32_t in_zp, float out_scale, int32_t out_zp, float alpha, int32_t i) {
    float real_input = in_scale * static_cast<float>(i - in_zp);
    float swish_value = real_input / (1.0f + expf(-alpha * real_input));
    float rescaled = roundf(swish_value * (1.0f / out_scale));
    int32_t q = static_cast<int32_t>(rescaled + out_zp);
    q = q > INT8_MAX ? INT8_MAX : (q < INT8_MIN ? INT8_MIN : q);
    return static_cast<int8_t>(q);
  }

  static void FillTable(std::vector<int8_t> *table, float in_scale, int32_t in_zp, float out_scale, int32_t out_zp,
                        float alpha) {
    table->assign(256, 0);
    for (int32_t i = INT8_MIN; i <= INT8_MAX; ++i) {
      (*table)[static_cast<size_t>(i + 128)] = RefLutEntry(in_scale, in_zp, out_scale, out_zp, alpha, i);
    }
  }
};

TEST_F(HiSparkSwishInt8Test, SwishLooksUpTable) {
  const float in_scale = 0.1f;
  const int32_t in_zp = 0;
  const float out_scale = 0.05f;
  const int32_t out_zp = 3;
  const float alpha = 1.0f;
  std::vector<int8_t> table;
  FillTable(&table, in_scale, in_zp, out_scale, out_zp, alpha);
  std::vector<int8_t> input = {127, 0, -128, 5, -5, 100, -100};
  std::vector<int8_t> output(input.size(), 0);
  int ret = SwishInt8(input.data(), static_cast<int>(input.size()), output.data(), table.data());
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], table[static_cast<size_t>(input[i] + 128)]) << "i = " << i;
  }
}

TEST_F(HiSparkSwishInt8Test, SwishAlphaOneMatchesReference) {
  const float in_scale = 1.0f;
  const int32_t in_zp = 0;
  const float out_scale = 1.0f;
  const int32_t out_zp = 0;
  const float alpha = 1.0f;
  std::vector<int8_t> table;
  FillTable(&table, in_scale, in_zp, out_scale, out_zp, alpha);
  std::vector<int8_t> input = {-5, -1, 0, 1, 3, 5, 10};
  std::vector<int8_t> output(input.size(), 0);
  (void)SwishInt8(input.data(), static_cast<int>(input.size()), output.data(), table.data());
  for (size_t i = 0; i < input.size(); ++i) {
    int32_t expected = RefLutEntry(in_scale, in_zp, out_scale, out_zp, alpha, input[i]);
    ASSERT_EQ(output[i], expected) << "i = " << i;
  }
}

TEST_F(HiSparkSwishInt8Test, SwishZeroLengthNoCrash) {
  std::vector<int8_t> table;
  FillTable(&table, 0.1f, 0, 0.05f, 3, 1.0f);
  std::vector<int8_t> src = {1};
  std::vector<int8_t> dst(1, 0);
  int ret = SwishInt8(src.data(), 0, dst.data(), table.data());
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(dst[0], 0) << "length 0 must not touch dst";
}

TEST_F(HiSparkSwishInt8Test, SwishNegativeAndEdgeValues) {
  const float in_scale = 0.1f;
  const int32_t in_zp = 0;
  const float out_scale = 0.05f;
  const int32_t out_zp = 3;
  const float alpha = 1.0f;
  std::vector<int8_t> table;
  FillTable(&table, in_scale, in_zp, out_scale, out_zp, alpha);
  std::vector<int8_t> input = {-100, -50, -10, 10, 50, 100, 127};
  std::vector<int8_t> output(input.size(), 0);
  (void)SwishInt8(input.data(), static_cast<int>(input.size()), output.data(), table.data());
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], table[static_cast<size_t>(input[i] + 128)]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
