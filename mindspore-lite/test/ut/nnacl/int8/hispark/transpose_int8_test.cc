/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#include <vector>
#include "nnacl_c/int8/transpose_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkTransposeInt8Test : public ::testing::Test {
 public:
  HiSparkTransposeInt8Test() {}
};

constexpr size_t task_id = 0;
constexpr int thread_num = 1;

// input shape: [4, 2]
TEST_F(HiSparkTransposeInt8Test, transpose_dim2) {
  std::vector<int8_t> input = {9, 9, 1, 2, 4, 2, 3, 8};
  std::vector<int8_t> benchmark = {9, 1, 4, 3, 9, 2, 2, 8};
  TransposeParameter parameter{};
  parameter.perm_[0] = 1;
  parameter.perm_[1] = 0;
  parameter.strides_[0] = 2;
  parameter.strides_[1] = 1;
  parameter.out_strides_[0] = 4;
  parameter.out_strides_[1] = 1;
  parameter.num_axes_ = 2;
  const int length = input.size();
  std::vector<int8_t> output(length);
  std::vector<int32_t> output_shape = {2, 4};
  int relu_ok = DoTransposeInt8(input.data(), output.data(), output_shape.data(), &parameter);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [3, 4, 2]
TEST_F(HiSparkTransposeInt8Test, transpose_dim3) {
  std::vector<int8_t> input = {7, 7, 7, 4, 7, 5, 9, 1, 1, 7, 9, 6, 7, 9, 9, 1, 8, 6, 3, 6, 9, 3, 9, 6};
  std::vector<int8_t> benchmark = {7, 7, 7, 9, 7, 4, 5, 1, 1, 9, 7, 9, 7, 6, 9, 1, 8, 3, 9, 9, 6, 6, 3, 6};
  TransposeParameter parameter{};
  parameter.perm_[0] = 0;
  parameter.perm_[1] = 2;
  parameter.perm_[2] = 1;
  parameter.strides_[0] = 8;
  parameter.strides_[1] = 2;
  parameter.strides_[2] = 1;
  parameter.out_strides_[0] = 8;
  parameter.out_strides_[1] = 4;
  parameter.out_strides_[2] = 1;
  parameter.num_axes_ = 3;
  const int length = input.size();
  std::vector<int8_t> output(length);
  std::vector<int32_t> output_shape = {3, 2, 4};
  int relu_ok = DoTransposeInt8(input.data(), output.data(), output_shape.data(), &parameter);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [3, 1, 3, 4]
TEST_F(HiSparkTransposeInt8Test, transpose_dim4) {
  std::vector<int8_t> input = {5, 4, 1, 6, 7, 9, 1, 0, 9, 2, 1, 2, 1, 6, 5, 4, 5, 3,
                               1, 1, 3, 6, 0, 9, 9, 6, 0, 0, 5, 4, 1, 6, 8, 5, 8, 6};
  std::vector<int8_t> benchmark = {5, 7, 9, 1, 5, 3, 9, 5, 8, 4, 9, 2, 6, 3, 6, 6, 4, 5,
                                   1, 1, 1, 5, 1, 0, 0, 1, 8, 6, 0, 2, 4, 1, 9, 0, 6, 6};
  TransposeParameter parameter{};
  parameter.perm_[0] = 3;
  parameter.perm_[1] = 0;
  parameter.perm_[2] = 1;
  parameter.perm_[3] = 2;
  parameter.strides_[0] = 12;
  parameter.strides_[1] = 12;
  parameter.strides_[2] = 4;
  parameter.strides_[3] = 1;
  parameter.out_strides_[0] = 9;
  parameter.out_strides_[1] = 3;
  parameter.out_strides_[2] = 3;
  parameter.out_strides_[3] = 1;
  parameter.num_axes_ = 4;
  const int length = input.size();
  std::vector<int8_t> output(length);
  std::vector<int32_t> output_shape = {4, 3, 1, 3};
  int relu_ok = DoTransposeInt8(input.data(), output.data(), output_shape.data(), &parameter);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [1, 3, 2, 2, 3]
TEST_F(HiSparkTransposeInt8Test, transpose_dim5) {
  std::vector<int8_t> input = {0, 3, 9, 1, 6, 9, 0, 7, 4, 1, 5, 5, 1, 9, 8, 9, 3, 9,
                               3, 4, 8, 2, 9, 1, 2, 0, 8, 0, 6, 3, 1, 5, 1, 5, 3, 0};
  std::vector<int8_t> benchmark = {0, 0, 1, 3, 2, 1, 3, 7, 9, 4, 0, 5, 9, 4, 8, 8, 8, 1,
                                   1, 1, 9, 2, 0, 5, 6, 5, 3, 9, 6, 3, 9, 5, 9, 1, 3, 0};
  TransposeParameter parameter{};
  parameter.perm_[0] = 0;
  parameter.perm_[1] = 3;
  parameter.perm_[2] = 4;
  parameter.perm_[3] = 1;
  parameter.perm_[4] = 2;
  parameter.strides_[0] = 36;
  parameter.strides_[1] = 12;
  parameter.strides_[2] = 6;
  parameter.strides_[3] = 3;
  parameter.strides_[4] = 1;
  parameter.out_strides_[0] = 36;
  parameter.out_strides_[1] = 18;
  parameter.out_strides_[2] = 6;
  parameter.out_strides_[3] = 2;
  parameter.out_strides_[4] = 1;
  parameter.num_axes_ = 5;
  const int length = input.size();
  std::vector<int8_t> output(length);
  std::vector<int32_t> output_shape = {1, 2, 3, 3, 2};
  int relu_ok = DoTransposeInt8(input.data(), output.data(), output_shape.data(), &parameter);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [3, 1, 3, 4, 3, 1]
TEST_F(HiSparkTransposeInt8Test, transpose_dim6) {
  std::vector<int8_t> input = {8, 9, 6, 6, 7, 9, 3, 9, 4, 7, 1, 9, 6, 8, 3, 4, 6, 8, 8, 1, 7, 4, 3, 1, 5, 3, 8,
                               3, 2, 2, 4, 3, 0, 5, 2, 4, 7, 7, 6, 5, 9, 8, 2, 6, 3, 4, 3, 6, 4, 2, 9, 2, 9, 1,
                               6, 1, 5, 5, 7, 8, 0, 7, 8, 9, 2, 5, 9, 0, 4, 3, 2, 0, 6, 8, 5, 3, 0, 9, 0, 0, 3,
                               9, 3, 7, 5, 5, 8, 6, 8, 5, 3, 6, 1, 3, 3, 8, 2, 2, 6, 9, 2, 5, 6, 0, 9, 2, 0, 5};
  std::vector<int8_t> benchmark = {8, 6, 3, 7, 6, 4, 8, 4, 5, 3, 4, 5, 9, 7, 9, 1, 8, 6, 1, 3, 3, 2, 3, 2, 6, 9, 4,
                                   9, 3, 8, 7, 1, 8, 2, 0, 4, 7, 5, 2, 4, 4, 2, 6, 5, 0, 9, 9, 3, 7, 9, 6, 3, 2, 9,
                                   1, 7, 7, 2, 0, 2, 6, 8, 3, 6, 9, 1, 5, 8, 8, 5, 4, 0, 6, 3, 0, 9, 5, 6, 3, 3, 2,
                                   9, 6, 2, 8, 0, 0, 3, 5, 8, 6, 3, 2, 2, 0, 0, 5, 9, 3, 7, 8, 5, 1, 8, 6, 5, 9, 5};
  TransposeParameter parameter{};
  parameter.perm_[0] = 0;
  parameter.perm_[1] = 4;
  parameter.perm_[2] = 2;
  parameter.perm_[3] = 3;
  parameter.perm_[4] = 1;
  parameter.perm_[5] = 5;
  parameter.strides_[0] = 36;
  parameter.strides_[1] = 36;
  parameter.strides_[2] = 12;
  parameter.strides_[3] = 3;
  parameter.strides_[4] = 1;
  parameter.strides_[5] = 1;
  parameter.out_strides_[0] = 36;
  parameter.out_strides_[1] = 12;
  parameter.out_strides_[2] = 4;
  parameter.out_strides_[3] = 1;
  parameter.out_strides_[4] = 1;
  parameter.out_strides_[5] = 1;
  parameter.num_axes_ = 6;
  const int length = input.size();
  std::vector<int8_t> output(length);
  std::vector<int32_t> output_shape = {3, 3, 3, 4, 1, 1};
  int relu_ok = DoTransposeInt8(input.data(), output.data(), output_shape.data(), &parameter);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [4, 2]
TEST_F(HiSparkTransposeInt8Test, transpose_dims) {
  std::vector<int8_t> input = {9, 9, 1, 2, 4, 2, 3, 8};
  std::vector<int8_t> benchmark = {9, 1, 4, 3, 9, 2, 2, 8};
  TransposeParameter parameter{};
  parameter.perm_[0] = 1;
  parameter.perm_[1] = 0;
  parameter.strides_[0] = 2;
  parameter.strides_[1] = 1;
  parameter.out_strides_[0] = 4;
  parameter.out_strides_[1] = 1;
  parameter.num_axes_ = 2;
  const int length = input.size();
  std::vector<int8_t> output(length);
  std::vector<int32_t> output_shape = {2, 4};
  TransposeDimsInt8(input.data(), output.data(), output_shape.data(), &parameter, task_id, thread_num);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
