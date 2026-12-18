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
#include "nnacl_c/int8/squeeze_int8.h"
#include "nnacl_c/squeeze_parameter.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSqueezeInt8Test : public ::testing::Test {
 public:
  HiSparkSqueezeInt8Test() {}

 protected:
  static int8_t ExpectedSqueeze(const QuantArg &in, const QuantArg &out, int8_t input) {
    const float output_inverse_scale = 1.0f / out.scale_;
    const float scale = in.scale_ * output_inverse_scale;
    const float bias = -static_cast<float>(in.zp_) * scale;
    int32_t output_tmp = static_cast<int32_t>(round(input * scale + bias)) + out.zp_;
    if (output_tmp > 127) {
      return 127;
    }
    if (output_tmp < -128) {
      return -128;
    }
    return static_cast<int8_t>(output_tmp);
  }
};

/**
 * 场景: task_id=0, thread_count=1, 常规量化参数, 输出覆盖饱和路径
 * 预期: 每个输出等于 round(input*scale+bias)+out_zp 并裁剪
 */
TEST_F(HiSparkSqueezeInt8Test, SqueezeQuantizesAllElements) {
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{0.5f, 0};
  SqueezeQuantArg squant{&in_quant, &out_quant};
  std::vector<int8_t> input = {-128, -5, 0, 3, 42, 100, 127};
  std::vector<int8_t> output(input.size(), 99);
  SqueezeInt8(input.data(), output.data(), &squant, static_cast<int>(input.size()), 0, 1);
  for (size_t i = 0; i < input.size(); ++i) {
    ASSERT_EQ(output[i], ExpectedSqueeze(in_quant, out_quant, input[i])) << "position " << i;
  }
}

/**
 * 场景: 带零点偏移, task_id=1, thread_count=3
 * 预期: 仅处理 i%3==1 的位置
 */
TEST_F(HiSparkSqueezeInt8Test, SqueezeMultiThreadSplitsWork) {
  QuantArg in_quant{0.5f, -7};
  QuantArg out_quant{0.25f, 3};
  SqueezeQuantArg squant{&in_quant, &out_quant};
  std::vector<int8_t> input = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int8_t> output(input.size(), 99);
  SqueezeInt8(input.data(), output.data(), &squant, static_cast<int>(input.size()), 1, 3);
  for (size_t i = 0; i < input.size(); ++i) {
    int8_t expected = 99;
    if (static_cast<int>(i) % 3 == 1) {
      expected = ExpectedSqueeze(in_quant, out_quant, input[i]);
    }
    ASSERT_EQ(output[i], expected) << "position " << i;
  }
}

/**
 * 场景: 大 scale 比触发上下饱和
 * 预期: 输出被裁剪到 127 或 -128
 */
TEST_F(HiSparkSqueezeInt8Test, SqueezeClampsAtInt8Bounds) {
  QuantArg in_quant{2.0f, 0};
  QuantArg out_quant{0.01f, 0};
  SqueezeQuantArg squant{&in_quant, &out_quant};
  std::vector<int8_t> input = {127, -128};
  std::vector<int8_t> output(2, 99);
  SqueezeInt8(input.data(), output.data(), &squant, 2, 0, 1);
  ASSERT_EQ(output[0], 127);
  ASSERT_EQ(output[1], -128);
}

/**
 * 场景: num=0
 * 预期: 不写任何输出
 */
TEST_F(HiSparkSqueezeInt8Test, SqueezeZeroNumWritesNothing) {
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{0.5f, 0};
  SqueezeQuantArg squant{&in_quant, &out_quant};
  std::vector<int8_t> input = {1, 2};
  std::vector<int8_t> output(2, -7);
  SqueezeInt8(input.data(), output.data(), &squant, 0, 0, 1);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -7) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
