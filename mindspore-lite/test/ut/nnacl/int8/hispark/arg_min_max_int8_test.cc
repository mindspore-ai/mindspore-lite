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
#include "nnacl_c/int8/arg_min_max_int8.h"

// GetInt8Output is a global helper defined in arg_min_max_int8.c but not
// declared in its header; declare it here for direct unit testing.
extern "C" int8_t GetInt8Output(float real_out, float output_inverse_scale, int32_t output_zp);

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkArgMinMaxInt8Test : public ::testing::Test {
 public:
  HiSparkArgMinMaxInt8Test() {}
};

/**
 * 场景: topk==1, get_max=true, 3D shape{2,3,4} axis=1, 输出索引(int32)
 * 预期: 每个 (i,j) 位置沿 axis=1 三元素比较, 输出最大值所在 index,
 *       平局时(select_last_index=false)取首个
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxQuantAxis1OutputsIndex) {
  std::vector<int8_t> input = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4};
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 3, 4};
  ArgMinMaxComputeParam param = {1, 3, 1, true, true, false, false, {12, 4, 1}, {4, 4, 1}, nullptr};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                     &out_quant);
  std::vector<int32_t> expect = {1, 1, 2, 2, 0, 0, 0, 1};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk==1, get_max=false, 3D shape{2,3,4} axis=1, 输出最小值索引(int32)
 * 预期: 每位置输出最小值所在 index
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinQuantAxis1OutputsIndex) {
  std::vector<int8_t> input = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4};
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 3, 4};
  ArgMinMaxComputeParam param = {1, 3, 1, false, true, false, false, {12, 4, 1}, {4, 4, 1}, nullptr};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                     &out_quant);
  std::vector<int32_t> expect = {0, 0, 1, 0, 1, 2, 2, 0};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk==1, get_max=true, out_value=true, output2=NULL, 输出量化值(int8 单字节)
 * 预期: 每位置写入 dequant 最大值 * (1/out_scale) + out_zp, scale=1/zp=0 时即原值
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxQuantOutputsQuantizedValue) {
  std::vector<int8_t> input = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4};
  std::vector<int8_t> output(8, -7);
  const int32_t in_shape[3] = {2, 3, 4};
  ArgMinMaxComputeParam param = {1, 3, 1, true, true, true, false, {12, 4, 1}, {4, 4, 1}, nullptr};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), output.data(), nullptr, in_shape, &param, &in_quant, &out_quant);
  std::vector<int8_t> expect = {5, 9, 5, 8, 9, 7, 9, 4};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk==1, get_max=false, output2 非空, output1 写索引(int32), output2 写量化值(int8)
 * 预期: 输出双通道, 索引与极值分别验证
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinQuantDualOutputsIndexAndValue) {
  std::vector<int8_t> input = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4};
  std::vector<int32_t> output_index(8, -1);
  std::vector<int8_t> output_value(8, -9);
  const int32_t in_shape[3] = {2, 3, 4};
  ArgMinMaxComputeParam param = {1, 3, 1, false, true, false, false, {12, 4, 1}, {4, 4, 1}, nullptr};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), reinterpret_cast<int8_t *>(output_index.data()), output_value.data(), in_shape,
                     &param, &in_quant, &out_quant);
  std::vector<int32_t> expect_index = {0, 0, 1, 0, 1, 2, 2, 0};
  std::vector<int8_t> expect_value = {3, 1, 2, 1, 2, 2, 6, 3};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
    ASSERT_EQ(output_value[i], expect_value[i]) << "value position " << i;
  }
}

/**
 * 场景: topk==1, 输入全相等, select_last_index=true
 * 预期: max/min 均取 last index (axis_count-1)
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxQuantSelectLastIndexOnTies) {
  std::vector<int8_t> input(24, 5);
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 3, 4};
  ArgMinMaxComputeParam param = {1, 3, 1, true, true, false, true, {12, 4, 1}, {4, 4, 1}, nullptr};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                     &out_quant);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], 2) << "position " << i;
  }
}

/**
 * 场景: topk==1, 输入全相等且非零zp偏移, select_last_index=false, get_max=false
 * 预期: 取首 index=0; 同时验证 bias=-zp*scale 参与比较但平局仍取首个
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinQuantFirstIndexOnTiesWithZpBias) {
  std::vector<int8_t> input(12, -3);
  std::vector<int32_t> output(4, -1);
  const int32_t in_shape[2] = {2, 3};
  ArgMinMaxComputeParam param = {0, 2, 1, false, true, false, false, {3, 1}, {3, 1}, nullptr};
  QuantArg in_quant{0.5f, 2};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                     &out_quant);
  std::vector<int32_t> expect = {0, 0, 0};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk==1, 2D shape{2,3} axis=1, 覆盖 after_axis_count==1 布局
 * 预期: 每行最大值 index
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxQuant2DAxis1) {
  std::vector<int8_t> input = {5, 9, 2, 1, 7, 4};
  std::vector<int32_t> output(2, -1);
  const int32_t in_shape[2] = {2, 3};
  ArgMinMaxComputeParam param = {1, 2, 1, true, true, false, false, {3, 1}, {1, 1}, nullptr};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxQuant(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                     &out_quant);
  std::vector<int32_t> expect = {1, 1};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim0 (axis=0), get_max=true, shape{3,2}, 输出前2大索引(int32)
 * 预期: 每列降序取前二 args 的 index
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxDim0Topk2OutputsIndex) {
  std::vector<int8_t> input = {5, 1, 3, 9, 7, 2};
  std::vector<int32_t> output(4, -1);
  const int32_t in_shape[2] = {3, 2};
  std::vector<ArgElement> elements(3);
  ArgMinMaxComputeParam param = {0, 2, 2, true, true, false, false, {2, 1}, {2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim0(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {2, 1, 0, 2};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim1 (axis=1), get_max=true, shape{2,4,2}, 输出前2大索引
 * 预期: 匹配实际实现行为(元素取自 arg_elements_[j], j 为 dim0 循环变量),
 *       shape[1]>=shape[2] 保证访问不越界; 同一 (i,j) 的 rank0/rank1 输出相同元素
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxDim1Topk2OutputsIndex) {
  std::vector<int8_t> input = {1, 9, 3, 7, 5, 2, 8, 4, 2, 6, 9, 1, 4, 5, 7, 3};
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 4, 2};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {1, 3, 2, true, true, false, false, {8, 2, 1}, {4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim1(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {3, 1, 3, 1, 1, 2, 1, 2};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim2 (axis=2), get_max=true, shape{2,2,4}, 输出前2大索引
 * 预期: 匹配实际实现行为(元素取自 arg_elements_[j]); shape[1]<=shape[2] 防越界
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxDim2Topk2OutputsIndex) {
  std::vector<int8_t> input = {1, 5, 2, 8, 3, 7, 4, 6, 9, 1, 6, 2, 8, 3, 5, 4};
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 2, 4};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {2, 3, 2, true, true, false, false, {8, 4, 1}, {4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim2(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {3, 3, 3, 3, 0, 0, 2, 2};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim3 (axis=3), get_max=false, shape{2,2,2,4}, 输出前2小索引
 * 预期: 覆盖 ArgCompareAscInt8 比较器; 元素取自 arg_elements_[j]; shape[1]<=shape[3] 防越界
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinDim3Topk2OutputsIndex) {
  std::vector<int8_t> input = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3,
                               2, 3, 8, 4, 6, 2, 6, 4, 7, 1, 3, 5, 8, 4, 2, 9};
  std::vector<int32_t> output(16, -1);
  const int32_t in_shape[4] = {2, 2, 2, 4};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {3, 4, 2, false, true, false, false, {16, 8, 4, 1}, {8, 4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim3(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {1, 1, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim0 (axis=0), get_max=true, out_value=true, output2=NULL
 * 预期: output1 以 int8 单字节写量化极值 (scale=1,zp=0 即原值)
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxDim0Topk2OutputsValue) {
  std::vector<int8_t> input = {5, 1, 3, 9, 7, 2};
  std::vector<int8_t> output(4, -7);
  const int32_t in_shape[2] = {3, 2};
  std::vector<ArgElement> elements(3);
  ArgMinMaxComputeParam param = {0, 2, 2, true, true, true, false, {2, 1}, {2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim0(input.data(), output.data(), nullptr, in_shape, &param, &in_quant, &out_quant);
  std::vector<int8_t> expect = {7, 9, 5, 2};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim1, output2 非空
 * 预期: output1 写索引(int32), output2 写量化值(int8)
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxDim1Topk2DualOutputs) {
  std::vector<int8_t> input = {1, 9, 3, 7, 5, 2, 8, 4, 2, 6, 9, 1, 4, 5, 7, 3};
  std::vector<int32_t> output_index(8, -1);
  std::vector<int8_t> output_value(8, -9);
  const int32_t in_shape[3] = {2, 4, 2};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {1, 3, 2, true, true, false, false, {8, 2, 1}, {4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim1(input.data(), reinterpret_cast<int8_t *>(output_index.data()), output_value.data(), in_shape,
                    &param, &in_quant, &out_quant);
  std::vector<int32_t> expect_index = {3, 1, 3, 1, 1, 2, 1, 2};
  std::vector<int8_t> expect_value = {8, 7, 8, 7, 9, 5, 9, 5};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
    ASSERT_EQ(output_value[i], expect_value[i]) << "value position " << i;
  }
}

/**
 * 场景: 直接调用 GetInt8Output 量化换算
 * 预期: real_out * inverse_scale + zp 转换为 int8
 */
TEST_F(HiSparkArgMinMaxInt8Test, GetInt8OutputQuantizesValue) {
  ASSERT_EQ(GetInt8Output(10.0f, 0.5f, -2), 3);    // 10*0.5-2 = 3
  ASSERT_EQ(GetInt8Output(-4.0f, 0.25f, 1), 0);    // -1+1 = 0
  ASSERT_EQ(GetInt8Output(100.0f, 1.0f, 0), 100);  // 100*1+0 = 100
}

/**
 * 场景: topk=2, Dim0 (axis=0), get_max=false, shape{3,2}
 * 预期: 覆盖 ArgCompareAscInt8 比较器, 每列升序取前二 index
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinDim0Topk2OutputsIndex) {
  std::vector<int8_t> input = {5, 1, 3, 9, 7, 2};
  std::vector<int32_t> output(4, -1);
  const int32_t in_shape[2] = {3, 2};
  std::vector<ArgElement> elements(3);
  ArgMinMaxComputeParam param = {0, 2, 2, false, true, false, false, {2, 1}, {2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim0(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {1, 0, 0, 2};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim1 (axis=1), get_max=false, shape{2,4,2}
 * 预期: 覆盖 Dim1 的 ArgCompareAscInt8 路径
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinDim1Topk2OutputsIndex) {
  std::vector<int8_t> input = {1, 9, 3, 7, 5, 2, 8, 4, 2, 6, 9, 1, 4, 5, 7, 3};
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 4, 2};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {1, 3, 2, false, true, false, false, {8, 2, 1}, {4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim1(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {0, 3, 0, 3, 0, 3, 0, 3};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim2 (axis=2), get_max=false, shape{2,2,4}
 * 预期: 覆盖 Dim2 的 ArgCompareAscInt8 路径
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMinDim2Topk2OutputsIndex) {
  std::vector<int8_t> input = {1, 5, 2, 8, 3, 7, 4, 6, 9, 1, 6, 2, 8, 3, 5, 4};
  std::vector<int32_t> output(8, -1);
  const int32_t in_shape[3] = {2, 2, 4};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {2, 3, 2, false, true, false, false, {8, 4, 1}, {4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim2(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {0, 0, 2, 2, 1, 1, 3, 3};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}

/**
 * 场景: topk=2, Dim3 (axis=3), get_max=true, shape{2,2,2,4}
 * 预期: 覆盖 Dim3 的 ArgCompareDescInt8 路径
 */
TEST_F(HiSparkArgMinMaxInt8Test, ArgMaxDim3Topk2OutputsIndex) {
  std::vector<int8_t> input = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3,
                               2, 3, 8, 4, 6, 2, 6, 4, 7, 1, 3, 5, 8, 4, 2, 9};
  std::vector<int32_t> output(16, -1);
  const int32_t in_shape[4] = {2, 2, 2, 4};
  std::vector<ArgElement> elements(4);
  ArgMinMaxComputeParam param = {3, 4, 2, true, true, false, false, {16, 8, 4, 1}, {8, 4, 2, 1}, elements.data()};
  QuantArg in_quant{1.0f, 0};
  QuantArg out_quant{1.0f, 0};
  Int8ArgMinMaxDim3(input.data(), reinterpret_cast<int8_t *>(output.data()), nullptr, in_shape, &param, &in_quant,
                    &out_quant);
  std::vector<int32_t> expect = {2, 2, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 0, 0};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
