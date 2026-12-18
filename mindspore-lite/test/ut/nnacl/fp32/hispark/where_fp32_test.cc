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
#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>
#include "nnacl_c/fp32/where_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkWhereFp32Test : public ::testing::Test {
 public:
  HiSparkWhereFp32Test() {}
};

TEST_F(HiSparkWhereFp32Test, WhereElementwise) {
  int n = 16;
  bool cond[16];
  std::vector<float> x(n);
  std::vector<float> y(n);
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    cond[i] = (i % 2 == 0);
    x[i] = static_cast<float>(i);
    y[i] = static_cast<float>(100 + i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = n;
  param.x_num_ = n;
  param.y_num_ = n;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], cond[i] ? x[i] : y[i]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereCondAllTrue) {
  int n = 8;
  bool cond[16];
  for (int ii = 0; ii < n; ++ii) {
    cond[ii] = true;
  }
  std::vector<float> x(n);
  std::vector<float> y(n);
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    x[i] = static_cast<float>(i);
    y[i] = static_cast<float>(50 + i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = n;
  param.x_num_ = n;
  param.y_num_ = n;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], x[i]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereCondAllFalse) {
  int n = 8;
  bool cond[16];
  for (int ii = 0; ii < n; ++ii) {
    cond[ii] = false;
  }
  std::vector<float> x(n);
  std::vector<float> y(n);
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    x[i] = static_cast<float>(i);
    y[i] = static_cast<float>(50 + i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = n;
  param.x_num_ = n;
  param.y_num_ = n;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], y[i]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereCondScalar) {
  int n = 12;
  bool cond[1] = {true};
  std::vector<float> x(n);
  std::vector<float> y(n);
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    x[i] = static_cast<float>(i);
    y[i] = static_cast<float>(-i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = 1;
  param.x_num_ = n;
  param.y_num_ = n;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], x[i]);
  }

  cond[0] = false;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], y[i]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereXScalar) {
  int n = 10;
  bool cond[16];
  std::vector<float> x = {7.5f};
  std::vector<float> y(n);
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    cond[i] = (i % 3 == 0);
    y[i] = static_cast<float>(10 + i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = n;
  param.x_num_ = 1;
  param.y_num_ = n;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], cond[i] ? x[0] : y[i]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereYScalar) {
  int n = 10;
  bool cond[16];
  std::vector<float> x(n);
  std::vector<float> y = {3.25f};
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    cond[i] = (i % 2 == 0);
    x[i] = static_cast<float>(i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = n;
  param.x_num_ = n;
  param.y_num_ = 1;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], cond[i] ? x[i] : y[0]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereAllScalar) {
  int n = 8;
  bool cond[1] = {false};
  std::vector<float> x = {1.0f};
  std::vector<float> y = {2.0f};
  std::vector<float> output(n, 0.0f);
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = 1;
  param.x_num_ = 1;
  param.y_num_ = 1;
  param.max_num_ = n;
  param.condition_ = cond;
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], 2.0f);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereMultiThread) {
  int n = 11;
  bool cond[16];
  std::vector<float> x(n);
  std::vector<float> y(n);
  std::vector<float> output(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    cond[i] = (i % 4 == 0);
    x[i] = static_cast<float>(i);
    y[i] = static_cast<float>(100 + i);
  }
  WhereArgs param;
  memset(&param, 0, sizeof(param));
  param.condition_num_ = n;
  param.x_num_ = n;
  param.y_num_ = n;
  param.max_num_ = n;
  param.condition_ = cond;
  int thread_num = 3;
  for (int task_id = 0; task_id < thread_num; ++task_id) {
    WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, task_id, thread_num);
  }
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], cond[i] ? x[i] : y[i]);
  }
}

TEST_F(HiSparkWhereFp32Test, WhereMultiThreadSingleTask) {
  constexpr int kSize = 9;
  bool cond[kSize];
  std::fill_n(cond, kSize, true);
  std::vector<float> x(kSize);
  std::iota(x.begin(), x.end(), 0.0f);
  std::vector<float> y(kSize, -1.0f);
  std::vector<float> output(kSize, 0.0f);
  WhereArgs param{};
  param.condition_num_ = kSize;
  param.x_num_ = kSize;
  param.y_num_ = kSize;
  param.max_num_ = kSize;
  param.condition_ = cond;
  // Four tasks split nine elements into ranges of length 3, 3, 3 and 0.
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 3, 4);
  ASSERT_EQ(output, std::vector<float>(kSize, 0.0f));
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 2, 4);
  const std::vector<float> expected = {0, 0, 0, 0, 0, 0, 6, 7, 8};
  ASSERT_EQ(output, expected);
  WhereWithTripleInputs(x.data(), y.data(), output.data(), &param, 0, 1);
  ASSERT_EQ(output, x);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
