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
#include <cstring>
#include <vector>
#include "nnacl_c/fp32/topk_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkTopkFp32Test : public ::testing::Test {
 public:
  HiSparkTopkFp32Test() {}
};

TEST_F(HiSparkTopkFp32Test, TopkFloatDescendingSorted) {
  std::vector<float> input = {3.0f, 1.0f, 4.0f, 1.5f, 2.0f, 0.5f};
  std::vector<float> output(3, 0.0f);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNode> nodes(6);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 6;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = true;
  param.sorted_ = true;
  param.topk_node_list_ = nodes.data();

  Topk(input.data(), output.data(), output_index.data(), &param);

  std::vector<float> expect_values = {4.0f, 3.0f, 2.0f};
  std::vector<int32_t> expect_indices = {2, 0, 4};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkFloatAscendingSorted) {
  std::vector<float> input = {3.0f, 1.0f, 4.0f, 1.5f, 2.0f, 0.5f};
  std::vector<float> output(3, 0.0f);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNode> nodes(6);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 6;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = false;
  param.sorted_ = true;
  param.topk_node_list_ = nodes.data();

  Topk(input.data(), output.data(), output_index.data(), &param);

  std::vector<float> expect_values = {0.5f, 1.0f, 1.5f};
  std::vector<int32_t> expect_indices = {5, 1, 3};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkFloatDescendingUnsortedRestoresIndex) {
  std::vector<float> input = {3.0f, 1.0f, 4.0f, 1.5f, 2.0f, 0.5f};
  std::vector<float> output(3, 0.0f);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNode> nodes(6);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 6;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = true;
  param.sorted_ = false;
  param.topk_node_list_ = nodes.data();

  Topk(input.data(), output.data(), output_index.data(), &param);

  // After descending sort the top-3 are (4.0, idx 2), (3.0, idx 0), (2.0, idx 4);
  // unsorted mode re-orders them by ascending index -> idx 0, 2, 4.
  std::vector<float> expect_values = {3.0f, 4.0f, 2.0f};
  std::vector<int32_t> expect_indices = {0, 2, 4};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkIntDescendingSorted) {
  std::vector<int32_t> input = {5, 3, 8, 1, 9, 2};
  std::vector<int32_t> output(3, 0);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNodeInt32> nodes(6);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 6;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = true;
  param.sorted_ = true;
  param.topk_node_list_ = nodes.data();

  TopkInt(input.data(), output.data(), output_index.data(), &param);

  std::vector<int32_t> expect_values = {9, 8, 5};
  std::vector<int32_t> expect_indices = {4, 2, 0};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkIntAscendingUnsorted) {
  std::vector<int32_t> input = {5, 3, 8, 1, 9, 2};
  std::vector<int32_t> output(3, 0);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNodeInt32> nodes(6);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 6;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = false;
  param.sorted_ = false;
  param.topk_node_list_ = nodes.data();

  TopkInt(input.data(), output.data(), output_index.data(), &param);

  // Ascending top-3 are (1, idx 3), (2, idx 5), (3, idx 1); unsorted mode sorts
  // them by ascending index -> idx 1, 3, 5.
  std::vector<int32_t> expect_values = {3, 1, 2};
  std::vector<int32_t> expect_indices = {1, 3, 5};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkFloatMultiOuterInnerLoop) {
  // Layout: [outer][dim][inner], outer=2, dim=4, inner=2.
  std::vector<float> input = {
    1.0f, 9.0f, 5.0f, 2.0f, 8.0f, 3.0f, 4.0f, 7.0f,  // outer 0
    6.0f, 1.0f, 3.0f, 8.0f, 7.0f, 2.0f, 0.0f, 5.0f   // outer 1
  };
  std::vector<float> output(2 * 2 * 2, 0.0f);
  std::vector<int32_t> output_index(2 * 2 * 2, 0);
  std::vector<TopkNode> nodes(4);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 4;
  param.outer_loop_num_ = 2;
  param.inner_loop_num_ = 2;
  param.k_ = 2;
  param.largest_ = true;
  param.sorted_ = true;
  param.topk_node_list_ = nodes.data();

  Topk(input.data(), output.data(), output_index.data(), &param);

  // outer 0, inner 0: [1,5,8,4] -> values [8,5] indices [2,1]
  // outer 0, inner 1: [9,2,3,7] -> values [9,7] indices [0,3]
  // outer 1, inner 0: [6,3,7,0] -> values [7,6] indices [2,0]
  // outer 1, inner 1: [1,8,2,5] -> values [8,5] indices [1,3]
  std::vector<float> expect_values = {8.0f, 9.0f, 5.0f, 7.0f, 7.0f, 8.0f, 6.0f, 5.0f};
  std::vector<int32_t> expect_indices = {2, 0, 1, 3, 2, 1, 0, 3};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkFloatKEqualsDimSize) {
  std::vector<float> input = {2.0f, 5.0f, 1.0f};
  std::vector<float> output(3, 0.0f);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNode> nodes(3);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 3;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = true;
  param.sorted_ = true;
  param.topk_node_list_ = nodes.data();

  Topk(input.data(), output.data(), output_index.data(), &param);

  std::vector<float> expect_values = {5.0f, 2.0f, 1.0f};
  std::vector<int32_t> expect_indices = {1, 0, 2};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}

TEST_F(HiSparkTopkFp32Test, TopkFloatDuplicateValuesStableByIndex) {
  std::vector<float> input = {4.0f, 4.0f, 2.0f, 4.0f};
  std::vector<float> output(3, 0.0f);
  std::vector<int32_t> output_index(3, 0);
  std::vector<TopkNode> nodes(4);

  TopkParameter param;
  memset(&param, 0, sizeof(param));
  param.dim_size_ = 4;
  param.outer_loop_num_ = 1;
  param.inner_loop_num_ = 1;
  param.k_ = 3;
  param.largest_ = true;
  param.sorted_ = true;
  param.topk_node_list_ = nodes.data();

  Topk(input.data(), output.data(), output_index.data(), &param);

  // Equal elements are ordered by their index: 4.0(idx 0), 4.0(idx 1), 4.0(idx 3).
  std::vector<float> expect_values = {4.0f, 4.0f, 4.0f};
  std::vector<int32_t> expect_indices = {0, 1, 3};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect_values[i]);
    ASSERT_EQ(output_index[i], expect_indices[i]);
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
