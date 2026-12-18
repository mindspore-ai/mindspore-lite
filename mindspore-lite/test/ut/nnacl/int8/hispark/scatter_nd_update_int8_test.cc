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
#include "nnacl_c/int8/scatter_nd_update_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkScatterNdUpdateInt8Test : public ::testing::Test {
 public:
  HiSparkScatterNdUpdateInt8Test() {}
};

/**
 * 场景: Int32 索引, 1D data, 用 update 覆盖指定位置
 * 预期: 其余位置保持 data 的 requant 值
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8Int32Basic) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int32_t> indices = {1};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret =
    ScatterNDUpdateInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 9, 3};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 负索引(-dim 到 -1) 按 n+dim 归一化
 * 预期: indices=[-1] 更新最后一个位置
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8NegativeIndex) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int32_t> indices = {-1};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret =
    ScatterNDUpdateInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 9};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: Int64 索引路径
 * 预期: 与 Int32 行为一致
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8Int64Basic) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int64_t> indices = {2};
  std::vector<int8_t> updates = {7};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret =
    ScatterNDUpdateInt8Int64(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 7};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 不同量纲 requant, data 与 updates 采用各自 scale 转换到输出
 * 预期: 初始 data*2/0.5, 被更新位置写入 updates*1/0.5
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8RequantScale) {
  std::vector<int8_t> data = {1, 2};
  std::vector<int32_t> indices = {0};
  std::vector<int8_t> updates = {2};
  std::vector<int8_t> output(2, -99);
  std::vector<int> data_shape = {2};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {2.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {0.5f, 0};
  int ret =
    ScatterNDUpdateInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {4, 8};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 索引越界 (>= dim 或 < -dim)
 * 预期: 返回 NNACL_ERR
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8OutOfRangeReturnsErr) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int32_t> indices = {3};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret =
    ScatterNDUpdateInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_ERR);
  std::vector<int32_t> indices_low = {-4};
  ret =
    ScatterNDUpdateInt8Int32(data.data(), indices_low.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_ERR);
}

/**
 * 场景: nullptr data
 * 预期: 返回 NNACL_NULL_PTR
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8NullDataReturnsErr) {
  std::vector<int32_t> indices = {0};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(1, -99);
  std::vector<int> data_shape = {1};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret =
    ScatterNDUpdateInt8Int32(nullptr, indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

/**
 * 场景: 2D data, 索引深度为 2
 * 预期: 坐标对 (1,0) 位置更新为 9
 */
TEST_F(HiSparkScatterNdUpdateInt8Test, ScatterNDUpdateInt8MultiDim) {
  std::vector<int8_t> data = {1, 2, 3, 4};
  std::vector<int32_t> indices = {1, 0};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(4, -99);
  std::vector<int> data_shape = {2, 2};
  std::vector<int> indices_shape = {1, 2};
  std::vector<int> updates_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret =
    ScatterNDUpdateInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 2,
                             indices_shape.data(), 2, updates_shape.data(), 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {1, 2, 9, 4};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
