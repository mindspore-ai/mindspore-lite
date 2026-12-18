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
#include <cmath>
#include <cstdint>
#include "nnacl_c/kernel/where.h"
#include "nnacl_c/int8/where_int8.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkWhereInt8Test : public ::testing::Test {
 public:
  HiSparkWhereInt8Test() {}

 protected:
  static int8_t RefElement(bool cond, int8_t x, int8_t y, const WhereQuantArg &arg) {
    float x_bias = -static_cast<float>(arg.in_args_.zp_) * arg.in_args_.scale_;
    float y_bias = -static_cast<float>(arg.y_args_.zp_) * arg.y_args_.scale_;
    float real_val = cond ? (static_cast<float>(x) * arg.in_args_.scale_ + x_bias)
                          : (static_cast<float>(y) * arg.y_args_.scale_ + y_bias);
    int32_t out_val = static_cast<int32_t>(roundf(real_val / arg.out_args_.scale_)) + arg.out_args_.zp_;
    out_val = out_val > 127 ? 127 : (out_val < -128 ? -128 : out_val);
    return static_cast<int8_t>(out_val);
  }

  static WhereQuantArg MakeArg(float x_scale, int32_t x_zp, float y_scale, int32_t y_zp, float out_scale,
                               int32_t out_zp) {
    WhereQuantArg arg;
    arg.in_args_.scale_ = x_scale;
    arg.in_args_.zp_ = x_zp;
    arg.y_args_.scale_ = y_scale;
    arg.y_args_.zp_ = y_zp;
    arg.out_args_.scale_ = out_scale;
    arg.out_args_.zp_ = out_zp;
    return arg;
  }
};

TEST_F(HiSparkWhereInt8Test, BasicSelection) {
  bool cond[] = {true, false, true, false};
  std::vector<int8_t> x = {1, 2, 3, 4};
  std::vector<int8_t> y = {10, 20, 30, 40};
  std::vector<int8_t> output(4, 0);
  WhereArgs param;
  param.condition_ = cond;
  param.condition_num_ = 4;
  param.x_num_ = 4;
  param.y_num_ = 4;
  param.max_num_ = 4;
  param.rank_ = 1;
  param.quant_arg_ = nullptr;
  WhereQuantArg arg = MakeArg(1, 0, 1, 0, 1, 0);
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), &param, 0, 1, &arg);
  std::vector<int8_t> expect = {1, 20, 3, 40};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkWhereInt8Test, ScalarBroadcastCondition) {
  bool cond[] = {true};
  std::vector<int8_t> x = {1, 2, 3};
  std::vector<int8_t> y = {10, 20, 30};
  std::vector<int8_t> output(3, 0);
  WhereArgs param;
  param.condition_ = cond;
  param.condition_num_ = 1;  // broadcasts condition
  param.x_num_ = 3;
  param.y_num_ = 3;
  param.max_num_ = 3;
  param.rank_ = 1;
  param.quant_arg_ = nullptr;
  WhereQuantArg arg = MakeArg(1, 0, 1, 0, 1, 0);
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), &param, 0, 1, &arg);
  std::vector<int8_t> expect = {1, 2, 3};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkWhereInt8Test, ScalarXAndYBroadcast) {
  bool cond[] = {false, true, false};
  std::vector<int8_t> x = {5};
  std::vector<int8_t> y = {9};
  std::vector<int8_t> output(3, 0);
  WhereArgs param;
  param.condition_ = cond;
  param.condition_num_ = 3;
  param.x_num_ = 1;  // broadcast x
  param.y_num_ = 1;  // broadcast y
  param.max_num_ = 3;
  param.rank_ = 1;
  param.quant_arg_ = nullptr;
  WhereQuantArg arg = MakeArg(1, 0, 1, 0, 1, 0);
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), &param, 0, 1, &arg);
  std::vector<int8_t> expect = {9, 5, 9};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkWhereInt8Test, MultiThreadTasks) {
  bool cond[] = {true, true, true, true};
  std::vector<int8_t> x = {1, 2, 3, 4};
  std::vector<int8_t> y = {10, 20, 30, 40};
  std::vector<int8_t> output(4, 0);
  WhereArgs param;
  param.condition_ = cond;
  param.condition_num_ = 4;
  param.x_num_ = 4;
  param.y_num_ = 4;
  param.max_num_ = 4;
  param.rank_ = 1;
  param.quant_arg_ = nullptr;
  WhereQuantArg arg = MakeArg(1, 0, 1, 0, 1, 0);
  // thread_num=2, UP_DIV(4,2)=2 strides
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), &param, 0, 2, &arg);
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), &param, 1, 2, &arg);
  std::vector<int8_t> expect = {1, 2, 3, 4};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkWhereInt8Test, QuantizedSelectionMatchesReference) {
  bool cond[] = {true, false, true};
  std::vector<int8_t> x = {10, 20, 30};
  std::vector<int8_t> y = {7, 7, 7};
  std::vector<int8_t> output(3, 0);
  WhereArgs param;
  param.condition_ = cond;
  param.condition_num_ = 3;
  param.x_num_ = 3;
  param.y_num_ = 3;
  param.max_num_ = 3;
  param.rank_ = 1;
  param.quant_arg_ = nullptr;
  WhereQuantArg arg = MakeArg(0.5f, 1, 0.25f, 2, 0.125f, 0);
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), &param, 0, 1, &arg);
  for (size_t i = 0; i < output.size(); ++i) {
    int8_t input_val = cond[i] ? x[i] : y[i];
    ASSERT_EQ(output[i], RefElement(cond[i], x[i], y[i], arg)) << "i = " << i;
    ASSERT_GE(static_cast<int32_t>(input_val), 0) << "i = " << i;
  }
}

TEST_F(HiSparkWhereInt8Test, NullParamNoWrite) {
  std::vector<int8_t> x = {1, 2, 3};
  std::vector<int8_t> y = {10, 20, 30};
  std::vector<int8_t> output(3, -99);
  WhereQuantArg arg = MakeArg(1, 0, 1, 0, 1, 0);
  WhereWithTripleInputsInt8(x.data(), y.data(), output.data(), nullptr, 0, 1, &arg);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -99) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
