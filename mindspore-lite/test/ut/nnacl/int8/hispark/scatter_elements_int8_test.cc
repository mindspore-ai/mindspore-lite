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
#include "nnacl_c/int8/scatter_elements_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkScatterElementsInt8Test : public ::testing::Test {
 public:
  HiSparkScatterElementsInt8Test() {}
};

/**
 * 场景: axis=1, 2D data [2,3]
 * 预期: 按 (row, col) 索引写入单个元素
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8Int32Axis1) {
  std::vector<int8_t> data = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> indices = {0, 2, 1, 0};
  std::vector<int8_t> updates = {9, 8, 7, 6};
  std::vector<int8_t> output(6, -99);
  std::vector<int> data_shape = {2, 3};
  std::vector<int> indices_shape = {2, 2};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterElementsInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  // out[0]=(0,0) 9, out[2]=(0,2) 8, out[4]=(1,1) 7, out[3]=(1,0) 6
  std::vector<int8_t> expect = {9, 2, 8, 6, 7, 6};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: axis=0, 对行维度 scatter
 * 预期: 按 (row, col) 行索引写入
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8Int32Axis0) {
  std::vector<int8_t> data = {1, 2, 3, 4};
  std::vector<int32_t> indices = {1, 0};
  std::vector<int8_t> updates = {7, 8};
  std::vector<int8_t> output(4, -99);
  std::vector<int> data_shape = {2, 2};
  std::vector<int> indices_shape = {2, 1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterElementsInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 0, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  // i=0 -> (row, col) = (1, 0) -> output[2] = 7, i=1 -> (0, 0) -> output[0] = 8
  std::vector<int8_t> expect = {8, 2, 7, 4};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 负索引归一化
 * 预期: index=-1 映射到 axis_size-1
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8NegativeIndex) {
  std::vector<int8_t> data = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> indices = {-1, 0};
  std::vector<int8_t> updates = {9, 7};
  std::vector<int8_t> output(6, -99);
  std::vector<int> data_shape = {2, 3};
  std::vector<int> indices_shape = {2, 1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterElementsInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  // i=0 -> (0, col=-1+3=2) -> output[2] = 9; i=1 -> (1, 0) -> output[3] = 7
  std::vector<int8_t> expect = {1, 2, 9, 7, 5, 6};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: Int64 索引路径
 * 预期: 与 Int32 行为一致
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8Int64Basic) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int64_t> indices = {2, 0};
  std::vector<int8_t> updates = {9, 8};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {2};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterElementsInt8Int64(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {8, 2, 9};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 不同量纲 requant
 * 预期: data 与 updates 分别转换到输出尺度
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8RequantScale) {
  std::vector<int8_t> data = {1, 2};
  std::vector<int32_t> indices = {1};
  std::vector<int8_t> updates = {2};
  std::vector<int8_t> output(2, -99);
  std::vector<int> data_shape = {2};
  std::vector<int> indices_shape = {1};
  QuantArg data_quant = {2.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {0.5f, 0};
  int ret = ScatterElementsInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<int8_t> expect = {4, 4};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: 索引越界
 * 预期: 返回 NNACL_ERR
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8OutOfRangeReturnsErr) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int32_t> indices = {3};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterElementsInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_ERR);
}

/**
 * 场景: 非法 axis
 * 预期: 返回 NNACL_PARAM_INVALID
 */
TEST_F(HiSparkScatterElementsInt8Test, ScatterElementsInt8InvalidAxisReturnsInvalid) {
  std::vector<int8_t> data = {1, 2, 3};
  std::vector<int32_t> indices = {0};
  std::vector<int8_t> updates = {9};
  std::vector<int8_t> output(3, -99);
  std::vector<int> data_shape = {3};
  std::vector<int> indices_shape = {1};
  QuantArg data_quant = {1.0f, 0};
  QuantArg updates_quant = {1.0f, 0};
  QuantArg output_quant = {1.0f, 0};
  int ret = ScatterElementsInt8Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 1, data_quant, updates_quant, output_quant);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
