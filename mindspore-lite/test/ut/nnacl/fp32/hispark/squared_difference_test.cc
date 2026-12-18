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
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/squared_difference.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSquaredDifferenceFp32Test : public ::testing::Test {
 public:
  HiSparkSquaredDifferenceFp32Test() {}
};

namespace {
std::vector<float> MakeData(int n) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) {
    v[i] = static_cast<float>(i % 7 - 3) * 0.25f;
  }
  return v;
}
}  // namespace

TEST_F(HiSparkSquaredDifferenceFp32Test, ElementBasic) {
  int n = 32;
  std::vector<float> in0 = MakeData(n);
  std::vector<float> in1 = MakeData(n + 3);
  std::vector<float> out(n, 0.0f);
  int ret = ElementSquaredDifference(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = (in0[i] - in1[i]) * (in0[i] - in1[i]);
    ASSERT_NEAR(out[i], ref, 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkSquaredDifferenceFp32Test, ElementSmallNum) {
  int n = 1;
  std::vector<float> in0 = {2.0f};
  std::vector<float> in1 = {1.0f};
  std::vector<float> out(n, 0.0f);
  int ret = ElementSquaredDifference(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_NEAR(out[0], 1.0f, 1e-5f);
}

TEST_F(HiSparkSquaredDifferenceFp32Test, ElementNotMultiple) {
  int n = 91;
  std::vector<float> in0 = MakeData(n);
  std::vector<float> in1 = MakeData(n + 1);
  std::vector<float> out(n, 0.0f);
  int ret = ElementSquaredDifference(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = (in0[i] - in1[i]) * (in0[i] - in1[i]);
    ASSERT_NEAR(out[i], ref, 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkSquaredDifferenceFp32Test, ElementAllZero) {
  int n = 16;
  std::vector<float> in0(n, 0.0f);
  std::vector<float> in1(n, 0.0f);
  std::vector<float> out(n, 1.0f);
  ElementSquaredDifference(in0.data(), in1.data(), out.data(), n);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(out[i], 0.0f);
  }
}

TEST_F(HiSparkSquaredDifferenceFp32Test, OptFirstScalar) {
  int n = 24;
  std::vector<float> in0 = {3.0f};
  std::vector<float> in1 = MakeData(n);
  std::vector<float> out(n, 0.0f);
  int ret = ElementOptSquaredDifference(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = (in0[0] - in1[i]) * (in0[0] - in1[i]);
    ASSERT_NEAR(out[i], ref, 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkSquaredDifferenceFp32Test, OptSecondScalar) {
  int n = 24;
  std::vector<float> in0 = MakeData(n);
  std::vector<float> in1 = {1.5f};
  std::vector<float> out(n, 0.0f);
  int ret = ElementOptSquaredDifference(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = (in0[i] - in1[0]) * (in0[i] - in1[0]);
    ASSERT_NEAR(out[i], ref, 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkSquaredDifferenceFp32Test, OptNotMultiple) {
  int n = 89;
  std::vector<float> in0 = MakeData(n);
  std::vector<float> in1 = {2.0f};
  std::vector<float> out(n, 0.0f);
  int ret = ElementOptSquaredDifference(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = (in0[i] - in1[0]) * (in0[i] - in1[0]);
    ASSERT_NEAR(out[i], ref, 1e-5f) << "idx " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
