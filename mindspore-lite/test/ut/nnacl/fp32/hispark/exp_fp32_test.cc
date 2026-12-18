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
#include <vector>
#include "nnacl_c/fp32/exp_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkExpFp32Test : public ::testing::Test {
 public:
  HiSparkExpFp32Test() {}
};

namespace {
std::vector<float> MakeExpInput(int n) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) {
    v[i] = (static_cast<float>(i % 9) - 4) * 0.25f;
  }
  return v;
}

void CheckExp(const std::vector<float> &input) {
  int num = static_cast<int>(input.size());
  std::vector<float> output(num, 0.0f);
  ExpFp32(input.data(), output.data(), num);
  for (int i = 0; i < num; ++i) {
    ASSERT_NEAR(output[i], std::exp(input[i]), 1e-4f) << "idx " << i;
  }
}
}  // namespace

TEST_F(HiSparkExpFp32Test, ExpBasic) { CheckExp(MakeExpInput(32)); }

TEST_F(HiSparkExpFp32Test, ExpSmallNum) { CheckExp(MakeExpInput(1)); }

TEST_F(HiSparkExpFp32Test, ExpNumNotMultipleOfSimd) { CheckExp(MakeExpInput(85)); }

TEST_F(HiSparkExpFp32Test, ExpZero) { CheckExp({0.0f}); }

TEST_F(HiSparkExpFp32Test, ExpAllZero) { CheckExp(std::vector<float>(64, 0.0f)); }

TEST_F(HiSparkExpFp32Test, ExpPositiveOnly) {
  std::vector<float> input(48);
  for (int i = 0; i < 48; ++i) {
    input[i] = static_cast<float>(i % 5) * 0.3f + 0.1f;
  }
  CheckExp(input);
}

TEST_F(HiSparkExpFp32Test, ExpNegativeOnly) {
  std::vector<float> input(48);
  for (int i = 0; i < 48; ++i) {
    input[i] = -static_cast<float>(i % 7) * 0.5f - 0.1f;
  }
  CheckExp(input);
}

TEST_F(HiSparkExpFp32Test, ExpLargeLength) {
  std::vector<float> input(1000);
  for (int i = 0; i < 1000; ++i) {
    input[i] = (static_cast<float>(i % 11) - 5) * 0.05f;
  }
  CheckExp(input);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
