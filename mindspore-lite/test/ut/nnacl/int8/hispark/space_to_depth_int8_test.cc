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
#include "nnacl_c/int8/space_to_depth_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSpaceToDepthInt8Test : public ::testing::Test {
 public:
  HiSparkSpaceToDepthInt8Test() {}

 protected:
  static int32_t QuantTransform(const QuantArg &in, const QuantArg &out, int8_t input) {
    const float output_inverse_scale = 1.0f / out.scale_;
    const float scale = in.scale_ * output_inverse_scale;
    const float bias = -static_cast<float>(in.zp_) * scale;
    int32_t tmp = static_cast<int32_t>(round(input * scale + bias)) + out.zp_;
    if (tmp > 127) {
      tmp = 127;
    }
    if (tmp < -128) {
      tmp = -128;
    }
    return tmp;
  }

  static std::vector<int32_t> ComputeStridesVec(const std::vector<int32_t> &shape) {
    std::vector<int32_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
      strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
  }

  static std::vector<int8_t> BuildExpected(const std::vector<int8_t> &input, const std::vector<int32_t> &in_shape,
                                           const std::vector<int32_t> &out_shape, int block_size, const QuantArg &in,
                                           const QuantArg &out) {
    const std::vector<int32_t> in_strides = ComputeStridesVec(in_shape);
    const std::vector<int32_t> out_strides = ComputeStridesVec(out_shape);
    const int c_in = in_shape[3];
    const int copy_size = block_size * c_in;
    std::vector<int8_t> expected(static_cast<size_t>(out_strides[0] * out_shape[0]), 0);
    for (int i = 0; i < out_shape[0]; ++i) {
      for (int j = 0; j < out_shape[1]; ++j) {
        for (int k = 0; k < out_shape[2]; ++k) {
          for (int l = 0; l < block_size; ++l) {
            for (int m = 0; m < copy_size; ++m) {
              const int in_idx =
                i * in_strides[0] + (j * block_size + l) * in_strides[1] + k * block_size * in_strides[2] + m;
              const int out_idx =
                i * out_strides[0] + j * out_strides[1] + k * out_strides[2] + l * block_size * c_in + m;
              expected[out_idx] = static_cast<int8_t>(QuantTransform(in, out, input[in_idx]));
            }
          }
        }
      }
    }
    return expected;
  }
};

/**
 * 场景: block_size=2, batch=2, 恒等量化参数, 单线程
 * 预期: 输出按 space-to-depth 语义重排且数值不变, 返回值 NNACL_OK
 */
TEST_F(HiSparkSpaceToDepthInt8Test, MapsBlocksToChannelsWithIdentityQuant) {
  const std::vector<int32_t> in_shape = {2, 4, 4, 2};
  const std::vector<int32_t> out_shape = {2, 2, 2, 8};
  const int block_size = 2;
  const int input_size = static_cast<int>(2 * 4 * 4 * 2);
  std::vector<int8_t> input(static_cast<size_t>(input_size));
  for (int i = 0; i < input_size; ++i) {
    input[i] = static_cast<int8_t>(i * 3 % 251 - 125);
  }
  std::vector<int8_t> output(static_cast<size_t>(input_size), 99);
  SpaceToDepthParameter param;
  param.block_size_ = block_size;
  param.op_parameter_.thread_num_ = 1;
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  const std::vector<int8_t> expected = BuildExpected(input, in_shape, out_shape, block_size, in_quant, out_quant);
  int ret = SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 0);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expected[i]) << "position " << i;
  }
}

/**
 * 场景: 带零点与 scale 的非恒等量化参数
 * 预期: 每个输出等于 round(in*scale+bias)+out_zp 并裁剪
 */
TEST_F(HiSparkSpaceToDepthInt8Test, QuantizesWithZpAndScale) {
  const std::vector<int32_t> in_shape = {1, 4, 4, 1};
  const std::vector<int32_t> out_shape = {1, 2, 2, 4};
  const int block_size = 2;
  std::vector<int8_t> input = {-128, -64, -1, 0, 1, 17, 63, 100, 127, -9, 5, 45, -33, 88, 12, -77};
  std::vector<int8_t> output(input.size(), 99);
  SpaceToDepthParameter param;
  param.block_size_ = block_size;
  param.op_parameter_.thread_num_ = 1;
  QuantArg in_quant{0.5f, -7};
  QuantArg out_quant{0.25f, 3};
  const std::vector<int8_t> expected = BuildExpected(input, in_shape, out_shape, block_size, in_quant, out_quant);
  int ret = SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 0);
  ASSERT_EQ(ret, NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expected[i]) << "position " << i;
  }
}

/**
 * 场景: thread_num=2 且 out_h=2, task_id 分别 0/1/2
 * 预期: task0 处理 h=0 行, task1 处理 h=1 行, task2 不写任何输出
 */
TEST_F(HiSparkSpaceToDepthInt8Test, TwoThreadsSplitRowsAndIdleTaskWritesNothing) {
  const std::vector<int32_t> in_shape = {1, 4, 4, 2};
  const std::vector<int32_t> out_shape = {1, 2, 2, 8};
  const int block_size = 2;
  std::vector<int8_t> input(static_cast<size_t>(1 * 4 * 4 * 2));
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 200) - 100);
  }
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  const std::vector<int8_t> expected = BuildExpected(input, in_shape, out_shape, block_size, in_quant, out_quant);

  std::vector<int8_t> output(input.size(), 99);
  SpaceToDepthParameter param;
  param.block_size_ = block_size;
  param.op_parameter_.thread_num_ = 2;
  ASSERT_EQ(SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 0),
            NNACL_OK);
  ASSERT_EQ(SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 1),
            NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expected[i]) << "position " << i;
  }

  std::vector<int8_t> idle_output(input.size(), 99);
  ASSERT_EQ(SpaceToDepthForNHWCInt8(input.data(), idle_output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 2),
            NNACL_OK);
  for (size_t i = 0; i < idle_output.size(); ++i) {
    ASSERT_EQ(idle_output[i], 99) << "idle output touched at " << i;
  }
}

/**
 * 场景: 大 scale 比值触发输出上下饱和
 * 预期: 输出被裁剪到 127 或 -128
 */
TEST_F(HiSparkSpaceToDepthInt8Test, ClampsAtInt8Bounds) {
  const std::vector<int32_t> in_shape = {1, 2, 4, 1};
  const std::vector<int32_t> out_shape = {1, 1, 2, 4};
  const int block_size = 2;
  std::vector<int8_t> input = {127, -128, 100, -100, 50, -50, 0, 1};
  std::vector<int8_t> output(input.size(), 99);
  SpaceToDepthParameter param;
  param.block_size_ = block_size;
  param.op_parameter_.thread_num_ = 1;
  QuantArg in_quant{4.0f, 0};
  QuantArg out_quant{0.01f, 0};
  const std::vector<int8_t> expected = BuildExpected(input, in_shape, out_shape, block_size, in_quant, out_quant);
  ASSERT_EQ(SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 0),
            NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expected[i]) << "position " << i;
  }
  ASSERT_EQ(output[0], 127);
}

/**
 * 场景: block_size=1, 输入输出通道数不变
 * 预期: 逐元素恒等映射, 数值只做量化变换
 */
TEST_F(HiSparkSpaceToDepthInt8Test, BlockSizeOneKeepsChannelCount) {
  const std::vector<int32_t> in_shape = {1, 2, 3, 4};
  const std::vector<int32_t> out_shape = {1, 2, 3, 4};
  const int block_size = 1;
  std::vector<int8_t> input(static_cast<size_t>(1 * 2 * 3 * 4));
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<int8_t>(static_cast<int>(i * 5 % 180) - 90);
  }
  std::vector<int8_t> output(input.size(), 99);
  SpaceToDepthParameter param;
  param.block_size_ = block_size;
  param.op_parameter_.thread_num_ = 1;
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  ASSERT_EQ(SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 0),
            NNACL_OK);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], input[i]) << "position " << i;
  }
}

/**
 * 场景: thread_num_ 为 0
 * 预期: 直接返回 NNACL_ERR, 输出缓冲区不被修改
 */
TEST_F(HiSparkSpaceToDepthInt8Test, ZeroThreadNumReturnsError) {
  const std::vector<int32_t> in_shape = {1, 4, 4, 2};
  const std::vector<int32_t> out_shape = {1, 2, 2, 8};
  const int block_size = 2;
  std::vector<int8_t> input(static_cast<size_t>(1 * 4 * 4 * 2), 1);
  std::vector<int8_t> output(input.size(), 99);
  SpaceToDepthParameter param;
  param.block_size_ = block_size;
  param.op_parameter_.thread_num_ = 0;
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  int ret = SpaceToDepthForNHWCInt8(input.data(), output.data(), in_shape.data(), out_shape.data(),
                                    static_cast<int>(in_shape.size()), &param, &in_quant, &out_quant, 0);
  ASSERT_EQ(ret, NNACL_ERR);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], 99) << "output touched at " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
