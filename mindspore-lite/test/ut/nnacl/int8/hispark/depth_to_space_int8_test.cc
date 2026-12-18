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
#include "nnacl_c/int8/depth_to_space_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkDepthToSpaceInt8Test : public ::testing::Test {
 public:
  HiSparkDepthToSpaceInt8Test() {}
};

/**
 * 场景: NHWC 模式, 1x2x4 -> 2x4x1, block=2
 * 预期: depth 维按 block 展开到空间维
 */
TEST_F(HiSparkDepthToSpaceInt8Test, DepthToSpaceNHWCDepthFirst) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int8_t> output(8, 0);
  std::vector<int32_t> in_shape = {1, 1, 2, 4};
  DepthToSpaceArgs param;
  param = {};
  param.in_stride_dim0_ = 8;
  param.in_stride_dim1_ = 8;
  param.in_stride_dim2_ = 4;
  param.out_stride_dim0_ = 8;
  param.out_stride_dim1_ = 4;
  param.out_stride_dim2_ = 1;
  param.data_type_size_ = 1;
  param.block_size_ = 2;
  QuantArg in_quant_arg = {1.0f, 0};
  QuantArg out_quant_arg = {1.0f, 0};
  DepthToSpaceForNHWCInt8(input.data(), output.data(), in_shape.data(), &param, &in_quant_arg, &out_quant_arg);
  std::vector<int8_t> expect = {1, 2, 5, 6, 3, 4, 7, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: NHWC 模式多行输入 2x2x4 -> 4x4x1
 * 预期: 每行独立展开
 */
TEST_F(HiSparkDepthToSpaceInt8Test, DepthToSpaceNHWCMultiRow) {
  std::vector<int8_t> input(16, 0);
  for (int i = 0; i < 16; ++i) {
    input[i] = static_cast<int8_t>(i + 1);
  }
  std::vector<int8_t> output(16, 0);
  std::vector<int32_t> in_shape = {1, 2, 2, 4};
  DepthToSpaceArgs param;
  param = {};
  param.in_stride_dim0_ = 16;
  param.in_stride_dim1_ = 8;
  param.in_stride_dim2_ = 4;
  param.out_stride_dim0_ = 16;
  param.out_stride_dim1_ = 4;
  param.out_stride_dim2_ = 1;
  param.data_type_size_ = 1;
  param.block_size_ = 2;
  QuantArg in_quant_arg = {1.0f, 0};
  QuantArg out_quant_arg = {1.0f, 0};
  DepthToSpaceForNHWCInt8(input.data(), output.data(), in_shape.data(), &param, &in_quant_arg, &out_quant_arg);
  std::vector<int8_t> expect = {1, 2, 5, 6, 3, 4, 7, 8, 9, 10, 13, 14, 11, 12, 15, 16};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: NHWC 模式 requant scale 换算
 * 预期: round(in * in_scale / out_scale)
 */
TEST_F(HiSparkDepthToSpaceInt8Test, DepthToSpaceNHWCRequant) {
  std::vector<int8_t> input = {2, 4, 6, 8, 10, 12, 14, 16};
  std::vector<int8_t> output(8, 0);
  std::vector<int32_t> in_shape = {1, 1, 2, 4};
  DepthToSpaceArgs param;
  param = {};
  param.in_stride_dim0_ = 8;
  param.in_stride_dim1_ = 8;
  param.in_stride_dim2_ = 4;
  param.out_stride_dim0_ = 8;
  param.out_stride_dim1_ = 4;
  param.out_stride_dim2_ = 1;
  param.data_type_size_ = 1;
  param.block_size_ = 2;
  QuantArg in_quant_arg = {0.5f, 0};
  QuantArg out_quant_arg = {1.0f, 0};
  DepthToSpaceForNHWCInt8(input.data(), output.data(), in_shape.data(), &param, &in_quant_arg, &out_quant_arg);
  std::vector<int8_t> expect = {1, 2, 5, 6, 3, 4, 7, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: CRD 模式 (channel 按 row-col 排列)
 * 预期: depth 通道按 CRD 规则映射到空间位置
 */
TEST_F(HiSparkDepthToSpaceInt8Test, DepthToSpaceCRDBasic) {
  std::vector<int8_t> input = {10, 11, 12, 13};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> in_shape = {1, 1, 1, 4};
  DepthToSpaceArgs param;
  param = {};
  param.in_stride_dim0_ = 4;
  param.in_stride_dim1_ = 4;
  param.in_stride_dim2_ = 4;
  param.out_stride_dim0_ = 4;
  param.out_stride_dim1_ = 2;
  param.out_stride_dim2_ = 1;
  param.data_type_size_ = 1;
  param.block_size_ = 2;
  QuantArg in_quant_arg = {1.0f, 0};
  QuantArg out_quant_arg = {1.0f, 0};
  DepthToSpaceCRDForNHWCInt8(input.data(), output.data(), in_shape.data(), &param, &in_quant_arg, &out_quant_arg);
  std::vector<int8_t> expect = {10, 11, 12, 13};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: CRD 模式 2x1x4 -> 4x2x1
 * 预期: 高度维展开时 CRD 规则在每行内生效
 */
TEST_F(HiSparkDepthToSpaceInt8Test, DepthToSpaceCRDMultiRow) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int8_t> output(8, 0);
  std::vector<int32_t> in_shape = {1, 2, 1, 4};
  DepthToSpaceArgs param;
  param = {};
  param.in_stride_dim0_ = 8;
  param.in_stride_dim1_ = 4;
  param.in_stride_dim2_ = 4;
  param.out_stride_dim0_ = 8;
  param.out_stride_dim1_ = 2;
  param.out_stride_dim2_ = 1;
  param.data_type_size_ = 1;
  param.block_size_ = 2;
  QuantArg in_quant_arg = {1.0f, 0};
  QuantArg out_quant_arg = {1.0f, 0};
  DepthToSpaceCRDForNHWCInt8(input.data(), output.data(), in_shape.data(), &param, &in_quant_arg, &out_quant_arg);
  std::vector<int8_t> expect = {1, 2, 3, 4, 5, 6, 7, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
