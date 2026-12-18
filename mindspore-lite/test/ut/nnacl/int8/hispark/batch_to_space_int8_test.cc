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
#include <cstdint>
#include <vector>
#include "nnacl_c/int8/batch_to_space_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkBatchToSpaceInt8Test : public ::testing::Test {
 public:
  HiSparkBatchToSpaceInt8Test() {}
};

/**
 * 场景: block=[2,2], out_n=1, 1x1x1 空间, 无裁剪
 * 预期: 4 个 batch 按 block 顺序铺开为 2x2 输出
 */
TEST_F(HiSparkBatchToSpaceInt8Test, BatchToSpaceNoCropBasic) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> in_shape = {4, 1, 1, 1};
  std::vector<int32_t> block = {2, 2};
  QuantArg in_quant_arg;
  in_quant_arg.scale_ = 1.0f;
  in_quant_arg.zp_ = 0;
  QuantArg out_quant_arg;
  out_quant_arg.scale_ = 1.0f;
  out_quant_arg.zp_ = 0;
  BatchToSpaceNoCropForNHWCInt8(input.data(), output.data(), in_shape.data(), 1, block.data(), &in_quant_arg,
                                &out_quant_arg);
  std::vector<int8_t> expect = {1, 2, 3, 4};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 无裁剪 + requant scale 换算
 * 预期: output = round(in * in_scale / out_scale)
 */
TEST_F(HiSparkBatchToSpaceInt8Test, BatchToSpaceNoCropRequant) {
  std::vector<int8_t> input = {16, 8, 24, 4};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> in_shape = {4, 1, 1, 1};
  std::vector<int32_t> block = {2, 2};
  QuantArg in_quant_arg;
  in_quant_arg.scale_ = 4.0f;
  in_quant_arg.zp_ = 0;
  QuantArg out_quant_arg;
  out_quant_arg.scale_ = 8.0f;
  out_quant_arg.zp_ = 0;
  BatchToSpaceNoCropForNHWCInt8(input.data(), output.data(), in_shape.data(), 1, block.data(), &in_quant_arg,
                                &out_quant_arg);
  std::vector<int8_t> expect = {8, 4, 12, 2};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 多输出 batch out_n=2, 每个 batch 保持独立
 * 预期: 四个位置的取值按 batch 偏移读取
 */
TEST_F(HiSparkBatchToSpaceInt8Test, BatchToSpaceNoCropMultipleN) {
  std::vector<int8_t> input = {1, 2, 11, 12, 3, 4, 13, 14};
  std::vector<int8_t> output(8, 0);
  std::vector<int32_t> in_shape = {4, 1, 1, 2};
  std::vector<int32_t> block = {2, 1};
  QuantArg in_quant_arg;
  in_quant_arg.scale_ = 1.0f;
  in_quant_arg.zp_ = 0;
  QuantArg out_quant_arg;
  out_quant_arg.scale_ = 1.0f;
  out_quant_arg.zp_ = 0;
  BatchToSpaceNoCropForNHWCInt8(input.data(), output.data(), in_shape.data(), 2, block.data(), &in_quant_arg,
                                &out_quant_arg);
  // n=0 取自 batch n=0 (bh=0,bw=0 / bh=1,bw=0), n=1 取自 batch n=1
  std::vector<int8_t> expect = {1, 2, 3, 4, 11, 12, 13, 14};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 裁剪 crops=[1,1,1,1], in 2x2, 保留中央 2x2
 * 预期: h_index/w_index 命中的像素按顺序写出
 */
TEST_F(HiSparkBatchToSpaceInt8Test, BatchToSpaceWithCropBasic) {
  std::vector<int8_t> input(16, 0);
  for (int i = 0; i < 16; ++i) {
    input[i] = static_cast<int8_t>(i);
  }
  std::vector<int8_t> output(16, -99);
  std::vector<int32_t> in_shape = {4, 2, 2, 1};
  std::vector<int32_t> block = {2, 2};
  std::vector<int32_t> crops = {1, 1, 1, 1};
  QuantArg in_quant_arg;
  in_quant_arg.scale_ = 1.0f;
  in_quant_arg.zp_ = 0;
  QuantArg out_quant_arg;
  out_quant_arg.scale_ = 1.0f;
  out_quant_arg.zp_ = 0;
  BatchToSpaceForNHWCInt8(input.data(), output.data(), in_shape.data(), 1, block.data(), crops.data(), &in_quant_arg,
                          &out_quant_arg);
  std::vector<int8_t> expect = {12, 9, 6, 3};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 裁剪 + requant
 * 预期: 输出按裁剪规则并经过 scale 换算
 */
TEST_F(HiSparkBatchToSpaceInt8Test, BatchToSpaceWithCropRequant) {
  std::vector<int8_t> input(16, 0);
  for (int i = 0; i < 16; ++i) {
    input[i] = static_cast<int8_t>(i * 2);
  }
  std::vector<int8_t> output(16, -99);
  std::vector<int32_t> in_shape = {4, 2, 2, 1};
  std::vector<int32_t> block = {2, 2};
  std::vector<int32_t> crops = {1, 1, 1, 1};
  QuantArg in_quant_arg;
  in_quant_arg.scale_ = 0.5f;
  in_quant_arg.zp_ = 0;
  QuantArg out_quant_arg;
  out_quant_arg.scale_ = 1.0f;
  out_quant_arg.zp_ = 0;
  BatchToSpaceForNHWCInt8(input.data(), output.data(), in_shape.data(), 1, block.data(), crops.data(), &in_quant_arg,
                          &out_quant_arg);
  std::vector<int8_t> expect = {12, 9, 6, 3};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
