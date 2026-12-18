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
 * WITHOUT WARRANTIES OR CONDITIONS ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>
#include "nnacl_c/fp32/space_to_batch_fp32.h"
#include "nnacl_c/int8/space_to_batch_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSpaceToBatchInt8Test : public ::testing::Test {
 public:
  HiSparkSpaceToBatchInt8Test() {}
};

/**
 * 场景: block=[2,1], 单 batch 无 padding 搬移
 * 预期: 输出按 block 搬移后的顺序
 */
TEST_F(HiSparkSpaceToBatchInt8Test, DoSpaceToBatchNHWCBasic) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int8_t> output(6, 0);
  std::vector<int32_t> block_sizes = {2, 1};
  std::vector<int32_t> in_shape = {1, 2, 3, 1};
  std::vector<int32_t> out_shape = {2, 1, 3, 1};
  DoSpaceToBatchNHWCInt8(input.data(), output.data(), block_sizes.data(), in_shape.data(), out_shape.data());
  std::vector<int8_t> expect = {1, 2, 3, 4, 5, 6};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 多 batch 输入, block=[2,2] 交织搬移
 * 预期: 各 batch 按 stride 交织重排
 */
TEST_F(HiSparkSpaceToBatchInt8Test, DoSpaceToBatchNHWCMultiBatch) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int8_t> output(8, 0);
  std::vector<int32_t> block_sizes = {2, 2};
  std::vector<int32_t> in_shape = {2, 2, 2, 1};
  std::vector<int32_t> out_shape = {8, 1, 1, 1};
  DoSpaceToBatchNHWCInt8(input.data(), output.data(), block_sizes.data(), in_shape.data(), out_shape.data());
  std::vector<int8_t> expect = {1, 5, 2, 6, 3, 7, 4, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: block=[2,2] 单 batch
 * 预期: 2x2 空间按位置拆分
 */
TEST_F(HiSparkSpaceToBatchInt8Test, DoSpaceToBatchNHWC2x2) {
  std::vector<int8_t> input = {5, 6, 7, 8};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> block_sizes = {2, 2};
  std::vector<int32_t> in_shape = {1, 2, 2, 1};
  std::vector<int32_t> out_shape = {4, 1, 1, 1};
  DoSpaceToBatchNHWCInt8(input.data(), output.data(), block_sizes.data(), in_shape.data(), out_shape.data());
  std::vector<int8_t> expect = {5, 6, 7, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: Padding 版本, 无实际 padding
 * 预期: 与无 padding 版本一致
 */
TEST_F(HiSparkSpaceToBatchInt8Test, DoSpaceToBatchPaddingNoPad) {
  SpaceToBatchParameter param;
  param = {};
  param.input_shape_[0] = 1;
  param.input_shape_[1] = 2;
  param.input_shape_[2] = 2;
  param.input_shape_[3] = 1;
  param.output_shape_[0] = 4;
  param.output_shape_[1] = 1;
  param.output_shape_[2] = 1;
  param.output_shape_[3] = 1;
  param.block_sizes_[0] = 2;
  param.block_sizes_[1] = 2;
  param.paddings_[0] = 0;
  param.paddings_[1] = 0;
  param.paddings_[2] = 0;
  param.paddings_[3] = 0;
  param.m_ = 2;
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  DoSpaceToBatchPaddingNHWCInt8(input.data(), output.data(), &param, 0);
  std::vector<int8_t> expect = {1, 2, 3, 4};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: Padding 版本, 四边 padding, 填充 zp
 * 预期: padding 区域填 zp, 唯一有效像素搬移到位
 */
TEST_F(HiSparkSpaceToBatchInt8Test, DoSpaceToBatchPaddingWithPadding) {
  SpaceToBatchParameter param;
  param = {};
  param.input_shape_[0] = 1;
  param.input_shape_[1] = 1;
  param.input_shape_[2] = 1;
  param.input_shape_[3] = 1;
  param.output_shape_[0] = 4;
  param.output_shape_[1] = 2;
  param.output_shape_[2] = 2;
  param.output_shape_[3] = 1;
  param.block_sizes_[0] = 2;
  param.block_sizes_[1] = 2;
  param.paddings_[0] = 1;
  param.paddings_[1] = 0;
  param.paddings_[2] = 1;
  param.paddings_[3] = 0;
  param.m_ = 2;
  std::vector<int8_t> input = {5};
  std::vector<int8_t> output(16, 0);
  DoSpaceToBatchPaddingNHWCInt8(input.data(), output.data(), &param, -1);
  std::vector<int8_t> expect = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 5, -1, -1, -1};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
