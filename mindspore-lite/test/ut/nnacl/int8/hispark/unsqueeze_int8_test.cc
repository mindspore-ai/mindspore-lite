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
#include "nnacl_c/int8/unsqueeze_int8.h"
#include "nnacl_c/unsqueeze_parameter.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkUnsqueezeInt8Test : public ::testing::Test {
 public:
  HiSparkUnsqueezeInt8Test() {}
};

/**
 * 场景: task_id=0, thread_count=1, 常规量化参数
 * 预期: 每个输出等于 output_zp + round(1/out_scale * in_scale * (input - in_zp))
 */
TEST_F(HiSparkUnsqueezeInt8Test, UnsqueezeQuantizesAllElements) {
  UnSqueezeQuantArg quant{nullptr, 0.0f, 0, 0, {1.0f, 0}, {0.5f, 0}};
  UnSqueezeParameter para{};
  para.quant_arg = quant;
  para.thread_count_ = 1;
  std::vector<int8_t> input = {-128, -5, 0, 3, 42, 100, 127};
  std::vector<int8_t> output(input.size(), 99);
  int ret = Int8Unsqueeze(input.data(), output.data(), &para, input.size(), 0);
  ASSERT_EQ(ret, 0);
  for (size_t i = 0; i < input.size(); ++i) {
    int32_t expected = 0 + static_cast<int32_t>(round(1 / 0.5f * 1.0f * (input[i] - 0)));
    ASSERT_EQ(output[i], static_cast<int8_t>(expected)) << "position " << i;
  }
}

/**
 * 场景: 零点偏移 + 分线程 (task_id=2, thread_count=4), 验证 stride 循环
 * 预期: 仅处理 i = task_id, task_id+thread, ... 位置
 */
TEST_F(HiSparkUnsqueezeInt8Test, UnsqueezeMultiThreadSplitsWork) {
  UnSqueezeQuantArg quant{nullptr, 0.0f, 0, 0, {0.5f, 10}, {0.25f, -4}};
  UnSqueezeParameter para{};
  para.quant_arg = quant;
  para.thread_count_ = 4;
  std::vector<int8_t> input = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<int8_t> output(input.size(), 99);
  int ret = Int8Unsqueeze(input.data(), output.data(), &para, input.size(), 2);
  ASSERT_EQ(ret, 0);
  for (size_t i = 0; i < input.size(); ++i) {
    int32_t expected = 99;
    if (static_cast<int>(i) % 4 == 2) {
      expected = -4 + static_cast<int32_t>(round(1 / 0.25f * 0.5f * (input[i] - 10)));
      expected = expected > 127 ? 127 : (expected < -128 ? -128 : expected);
    }
    ASSERT_EQ(output[i], static_cast<int8_t>(expected)) << "position " << i;
  }
}

/**
 * 场景: output_scale 为 0
 * 预期: 通过 NNACL_CHECK_ZERO_RETURN_ERR 提前返回错误 (返回值为非 0)
 */
TEST_F(HiSparkUnsqueezeInt8Test, UnsqueezeZeroOutputScaleReturnsError) {
  UnSqueezeQuantArg quant{nullptr, 0.0f, 0, 0, {1.0f, 0}, {0.0f, 0}};
  UnSqueezeParameter para{};
  para.quant_arg = quant;
  para.thread_count_ = 1;
  std::vector<int8_t> input = {1, 2, 3};
  std::vector<int8_t> output(3, 99);
  int ret = Int8Unsqueeze(input.data(), output.data(), &para, input.size(), 0);
  ASSERT_NE(ret, 0);
}

/**
 * 场景: data_size=0
 * 预期: 不写任何输出, 返回 0
 */
TEST_F(HiSparkUnsqueezeInt8Test, UnsqueezeZeroSizeWritesNothing) {
  UnSqueezeQuantArg quant{nullptr, 0.0f, 0, 0, {1.0f, 0}, {0.5f, 0}};
  UnSqueezeParameter para{};
  para.quant_arg = quant;
  para.thread_count_ = 1;
  std::vector<int8_t> input = {1, 2};
  std::vector<int8_t> output(2, -7);
  int ret = Int8Unsqueeze(input.data(), output.data(), &para, 0, 0);
  ASSERT_EQ(ret, 0);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -7) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
