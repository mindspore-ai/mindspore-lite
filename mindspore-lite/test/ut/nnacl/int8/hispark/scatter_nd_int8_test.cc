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
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/scatter_nd_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkScatterNdInt8Test : public ::testing::Test {
 public:
  HiSparkScatterNdInt8Test() {}
};

/**
 * 场景: 1D 输出, indices=[0,2] 常规 scatter
 * 预期: 更新位置写入量化后的 update, 未更新位置填 output_zp
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8Basic) {
  std::vector<int32_t> indices = {0, 2};
  std::vector<int8_t> updates = {10, 30};
  std::vector<int8_t> output(3, 0);
  std::vector<int> output_shape = {3};
  std::vector<int> indices_shape = {2, 1};
  std::vector<int> updates_shape = {2};
  QuantArg updates_quant;
  updates_quant.scale_ = 1.0f;
  updates_quant.zp_ = 0;
  QuantArg output_quant;
  output_quant.scale_ = 1.0f;
  output_quant.zp_ = -128;
  int ret = ScatterNDInt8Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 1,
                               indices_shape.data(), 2, updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {-118, -128, -98};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 重复索引, 累加后再量化
 * 预期: output[0] = (u0+u1) 与 output scale 换算
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8DuplicateIndexAccumulate) {
  std::vector<int32_t> indices = {0, 0};
  std::vector<int8_t> updates = {10, 20};
  std::vector<int8_t> output(3, 0);
  std::vector<int> output_shape = {3};
  std::vector<int> indices_shape = {2, 1};
  std::vector<int> updates_shape = {2};
  QuantArg updates_quant;
  updates_quant.scale_ = 1.0f;
  updates_quant.zp_ = 0;
  QuantArg output_quant;
  output_quant.scale_ = 1.0f;
  output_quant.zp_ = -128;
  int ret = ScatterNDInt8Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 1,
                               indices_shape.data(), 2, updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {-98, -128, -128};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 输入输出 scale 不同, 需要 requant
 * 预期: output = (update-zp)*in_scale/out_scale + out_zp
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8RequantScale) {
  std::vector<int32_t> indices = {0, 1};
  std::vector<int8_t> updates = {3, 5};
  std::vector<int8_t> output(2, -99);
  std::vector<int> output_shape = {2};
  std::vector<int> indices_shape = {2, 1};
  std::vector<int> updates_shape = {2};
  QuantArg updates_quant;
  updates_quant.scale_ = 2.0f;
  updates_quant.zp_ = 0;
  QuantArg output_quant;
  output_quant.scale_ = 0.5f;
  output_quant.zp_ = 0;
  int ret = ScatterNDInt8Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 1,
                               indices_shape.data(), 2, updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {12, 20};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 2D 输出, 每个索引更新一个元素
 * 预期: 每个坐标对写入其对应单元, 未命中位置保持 output_zp
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8MultiDim) {
  std::vector<int32_t> indices = {0, 0, 1, 0};
  std::vector<int8_t> updates = {1, 2};
  std::vector<int8_t> output(4, 0);
  std::vector<int> output_shape = {2, 2};
  std::vector<int> indices_shape = {2, 2};
  std::vector<int> updates_shape = {2};
  QuantArg updates_quant;
  updates_quant.scale_ = 1.0f;
  updates_quant.zp_ = 0;
  QuantArg output_quant;
  output_quant.scale_ = 1.0f;
  output_quant.zp_ = -128;
  int ret = ScatterNDInt8Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {-127, -128, -126, -128};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 索引越界
 * 预期: 返回 NNACL_ERR
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8InvalidIndexReturnsErr) {
  std::vector<int32_t> indices = {3};
  std::vector<int8_t> updates = {10};
  std::vector<int8_t> output(3, 0);
  std::vector<int> output_shape = {3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterNDInt8Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 1,
                               indices_shape.data(), 2, updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_ERR);
}

/**
 * 场景: 空指针参数
 * 预期: 返回 NNACL_ERR (NNACL_NULL_PTR)
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8NullInputReturnsErr) {
  std::vector<int8_t> updates = {10};
  std::vector<int8_t> output(1, 0);
  std::vector<int> output_shape = {1};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterNDInt8Int32(nullptr, updates.data(), output.data(), output_shape.data(), 1, indices_shape.data(), 2,
                               updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

/**
 * 场景: indices_rank 小于 2
 * 预期: 返回 NNACL_PARAM_INVALID
 */
TEST_F(HiSparkScatterNdInt8Test, ScatterNDInt8InvalidRankReturnsInvalid) {
  std::vector<int32_t> indices = {0, 1};
  std::vector<int8_t> updates = {10, 20};
  std::vector<int8_t> output(2, 0);
  std::vector<int> output_shape = {2};
  std::vector<int> indices_shape = {2};
  std::vector<int> updates_shape = {2};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterNDInt8Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 1,
                               indices_shape.data(), 1, updates_shape.data(), 1, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
