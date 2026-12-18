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
#include "nnacl_c/int8/dynamic_gather_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkDynamicGatherInt8Test : public ::testing::Test {
 public:
  HiSparkDynamicGatherInt8Test() {}
};

/**
 * 场景: outer=1, inner=2, limit=3, indices=[1,0] 常规场景
 * 预期: 每个输出 = (src[j] - zp) * scale, 按索引选取
 */
TEST_F(HiSparkDynamicGatherInt8Test, DynamicGatherSelectsByIndices) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};  // 3 slices, inner=2
  std::vector<int32_t> indices = {1, 0};
  std::vector<float> scale_in = {0.1f, 0.2f, 0.3f};
  std::vector<int32_t> zp_in = {0, 1, 2};
  std::vector<float> output(4, -99.0f);
  DynamicGather(input.data(), 1, 2, 3, indices.data(), 2, output.data(), scale_in.data(), zp_in.data());
  // index=1: src[2],src[3]=3,4 ; scale=0.2 zp=1 -> (3-1)*0.2=0.4, (4-1)*0.2=0.6
  // index=0: src[0],src[1]=1,2 ; scale=0.1 zp=0 -> 0.1, 0.2
  std::vector<float> expect = {0.4f, 0.6f, 0.1f, 0.2f};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_NEAR(output[i], expect[i], 1e-6) << "position " << i;
  }
}

/**
 * 场景: 负索引处理, indices=[-1] -> limit-1
 * 预期: 负索引加 limit 后选取
 */
TEST_F(HiSparkDynamicGatherInt8Test, DynamicGatherHandlesNegativeIndices) {
  std::vector<int8_t> input = {7, 8, 9};  // 3 slices, inner=1
  std::vector<int32_t> indices = {-1, -3};
  std::vector<float> scale_in = {1.0f, 2.0f, 3.0f};
  std::vector<int32_t> zp_in = {0, 0, 0};
  std::vector<float> output(2, -99.0f);
  DynamicGather(input.data(), 1, 1, 3, indices.data(), 2, output.data(), scale_in.data(), zp_in.data());
  ASSERT_NEAR(output[0], 9 * 3.0f, 1e-6);  // -1 -> 2, scale 3
  ASSERT_NEAR(output[1], 7 * 1.0f, 1e-6);  // -3 -> 0, scale 1
}

/**
 * 场景: outer=2 多批次
 * 预期: 每个批次独立处理
 */
TEST_F(HiSparkDynamicGatherInt8Test, DynamicGatherMultipleOuter) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};  // 2 outer * 3 slices * inner=2
  std::vector<int32_t> indices = {2, 0};
  std::vector<float> scale_in = {1.0f, 1.0f, 2.0f};
  std::vector<int32_t> zp_in = {0, 10, 0};
  std::vector<float> output(8, -99.0f);
  DynamicGather(input.data(), 2, 2, 3, indices.data(), 2, output.data(), scale_in.data(), zp_in.data());
  // outer0: index=2 -> src[4],src[5]=5,6 scale2 zp0 -> 10,12 ; index=0 -> src[0],src[1]=1,2 scale1 zp0 -> 1,2
  // outer1: index=2 -> src[10],src[11]=11,12 scale2 zp0 -> 22,24 ; index=0 -> src[6],src[7]=7,8 scale1 zp0 -> 7,8
  std::vector<float> expect = {10.0f, 12.0f, 1.0f, 2.0f, 22.0f, 24.0f, 7.0f, 8.0f};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_NEAR(output[i], expect[i], 1e-6) << "position " << i;
  }
}

/**
 * 场景: indices 为空 (indices_element_size=0)
 * 预期: 不写任何输出
 */
TEST_F(HiSparkDynamicGatherInt8Test, DynamicGatherZeroIndicesWritesNothing) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int32_t> indices = {0};
  std::vector<float> scale_in = {1.0f};
  std::vector<int32_t> zp_in = {0};
  std::vector<float> output(4, -99.0f);
  DynamicGather(input.data(), 1, 2, 2, indices.data(), 0, output.data(), scale_in.data(), zp_in.data());
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -99.0f) << "position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
