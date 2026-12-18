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
#include "nnacl_c/fp32/topk_fp32.h"
#include "nnacl_c/int8/topk_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkTopkInt8Test : public ::testing::Test {
 public:
  HiSparkTopkInt8Test() {}
};

/**
 * 场景: dim_size=4, inner=2, outer=1, largest=true, sorted=true 常规降序
 * 预期: 取前 3 大值并输出到对应位置
 */
TEST_F(HiSparkTopkInt8Test, TopkInt8LargestSorted) {
  std::vector<int8_t> input = {5, 50, 10, 100, 15, 120, 20, 127};
  std::vector<int8_t> output(6, 0);
  std::vector<int32_t> output_index(6, -1);
  std::vector<TopkNodeInt8> topk_nodes(4);
  TopkParameter parameter = {};
  parameter.dim_size_ = 4;
  parameter.outer_loop_num_ = 1;
  parameter.inner_loop_num_ = 2;
  parameter.k_ = 3;
  parameter.largest_ = true;
  parameter.sorted_ = true;
  parameter.topk_node_list_ = topk_nodes.data();
  TopkInt8(input.data(), output.data(), output_index.data(), &parameter);
  std::vector<int8_t> expect = {20, 127, 15, 120, 10, 100};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
  std::vector<int32_t> expect_index = {3, 3, 2, 2, 1, 1};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
  }
}

/**
 * 场景: largest=false 升序排列
 * 预期: 取前 3 小值
 */
TEST_F(HiSparkTopkInt8Test, TopkInt8SmallestSorted) {
  std::vector<int8_t> input = {5, 50, 10, 100, 15, 120, 20, 127};
  std::vector<int8_t> output(6, 0);
  std::vector<int32_t> output_index(6, -1);
  std::vector<TopkNodeInt8> topk_nodes(4);
  TopkParameter parameter = {};
  parameter.dim_size_ = 4;
  parameter.outer_loop_num_ = 1;
  parameter.inner_loop_num_ = 2;
  parameter.k_ = 3;
  parameter.largest_ = false;
  parameter.sorted_ = true;
  parameter.topk_node_list_ = topk_nodes.data();
  TopkInt8(input.data(), output.data(), output_index.data(), &parameter);
  std::vector<int8_t> expect = {5, 50, 10, 100, 15, 120};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
  std::vector<int32_t> expect_index = {0, 0, 1, 1, 2, 2};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
  }
}

/**
 * 场景: sorted=false 输出按原索引顺序排列
 * 预期: 选出前 k 大后按索引升序输出
 */
TEST_F(HiSparkTopkInt8Test, TopkInt8NotSortedRestoresIndexOrder) {
  std::vector<int8_t> input = {5, 50, 10, 100, 15, 120, 20, 127};
  std::vector<int8_t> output(6, 0);
  std::vector<int32_t> output_index(6, -1);
  std::vector<TopkNodeInt8> topk_nodes(4);
  TopkParameter parameter = {};
  parameter.dim_size_ = 4;
  parameter.outer_loop_num_ = 1;
  parameter.inner_loop_num_ = 2;
  parameter.k_ = 3;
  parameter.largest_ = true;
  parameter.sorted_ = false;
  parameter.topk_node_list_ = topk_nodes.data();
  TopkInt8(input.data(), output.data(), output_index.data(), &parameter);
  std::vector<int8_t> expect = {10, 100, 15, 120, 20, 127};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
  std::vector<int32_t> expect_index = {1, 1, 2, 2, 3, 3};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
  }
}

/**
 * 场景: outer=2 多批次, 每批独立 top-k
 * 预期: 各批次输出的值互不干扰
 */
TEST_F(HiSparkTopkInt8Test, TopkInt8MultipleOuter) {
  std::vector<int8_t> input = {3, 1, 2, 10, 30, 20};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> output_index(4, -1);
  std::vector<TopkNodeInt8> topk_nodes(3);
  TopkParameter parameter = {};
  parameter.dim_size_ = 3;
  parameter.outer_loop_num_ = 2;
  parameter.inner_loop_num_ = 1;
  parameter.k_ = 2;
  parameter.largest_ = true;
  parameter.sorted_ = true;
  parameter.topk_node_list_ = topk_nodes.data();
  TopkInt8(input.data(), output.data(), output_index.data(), &parameter);
  std::vector<int8_t> expect = {3, 2, 30, 20};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
  std::vector<int32_t> expect_index = {0, 2, 1, 2};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
  }
}

/**
 * 场景: 元素含有重复值, 平局时按索引小的在前
 * 预期: 相同值按索引升序稳定处理
 */
TEST_F(HiSparkTopkInt8Test, TopkInt8TieBreakByIndex) {
  std::vector<int8_t> input = {7, 7, 7, 6};
  std::vector<int8_t> output(3, 0);
  std::vector<int32_t> output_index(3, -1);
  std::vector<TopkNodeInt8> topk_nodes(4);
  TopkParameter parameter = {};
  parameter.dim_size_ = 4;
  parameter.outer_loop_num_ = 1;
  parameter.inner_loop_num_ = 1;
  parameter.k_ = 3;
  parameter.largest_ = true;
  parameter.sorted_ = true;
  parameter.topk_node_list_ = topk_nodes.data();
  TopkInt8(input.data(), output.data(), output_index.data(), &parameter);
  std::vector<int8_t> expect = {7, 7, 7};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
  std::vector<int32_t> expect_index = {0, 1, 2};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
  }
}

/**
 * 场景: k 等于 dim_size, 全量输出
 * 预期: 输出即为降序排列的完整序列
 */
TEST_F(HiSparkTopkInt8Test, TopkInt8KEqualsDimSize) {
  std::vector<int8_t> input = {4, 1, 3, 2};
  std::vector<int8_t> output(4, 0);
  std::vector<int32_t> output_index(4, -1);
  std::vector<TopkNodeInt8> topk_nodes(4);
  TopkParameter parameter = {};
  parameter.dim_size_ = 4;
  parameter.outer_loop_num_ = 1;
  parameter.inner_loop_num_ = 1;
  parameter.k_ = 4;
  parameter.largest_ = true;
  parameter.sorted_ = true;
  parameter.topk_node_list_ = topk_nodes.data();
  TopkInt8(input.data(), output.data(), output_index.data(), &parameter);
  std::vector<int8_t> expect = {4, 3, 2, 1};
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "position " << i;
  }
  std::vector<int32_t> expect_index = {0, 2, 3, 1};
  for (size_t i = 0; i < expect_index.size(); ++i) {
    ASSERT_EQ(output_index[i], expect_index[i]) << "index position " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
