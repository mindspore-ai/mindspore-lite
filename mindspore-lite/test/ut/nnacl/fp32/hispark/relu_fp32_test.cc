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
#include <iostream>
#include <cmath>
#include "nnacl_c/fp32/activation_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReluFp32Test : public ::testing::Test {
 public:
  HiSparkReluFp32Test() {}
};

// if all element of vector is inf

// benchmark torch
/* import torch
import torch.nn as nn
relu = nn.ReLU()
input_data = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0, -6.0], dtype=torch.float32)
output = relu(input_data)
print("ReLU output:\n", output) */

TEST_F(HiSparkReluFp32Test, positive_inputScaler) {
  std::vector<float> input = {1.0f};
  std::vector<float> benchmark = {1.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputVector) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, negative_inputVector) {
  std::vector<float> input = {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f};
  std::vector<float> benchmark = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, hybrid_inputVector) {
  std::vector<float> input = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  std::vector<float> benchmark = {1.0f, 0.0f, 3.0f, 0.0f, 5.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, inputinf) {
  std::vector<float> input = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  // if inf input, output is inf
  std::vector<float> benchmark = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = vectors_are_all_inf(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, input_minusinf) {
  std::vector<float> input = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  // if -inf input, output is 0
  std::vector<float> benchmark = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, inputnan) {
  std::vector<float> input = {std::nanf(""), std::nanf(""), std::nanf(""), std::nanf(""), std::nanf(""), std::nanf("")};
  // if nan input, output is 0
  std::vector<float> benchmark = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputScaler_int32) {
  std::vector<int32_t> input = {1};
  std::vector<int32_t> benchmark = {1};
  const int length = input.size();
  std::vector<int32_t> output(length);
  int relu_ok = Int32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputVector_int32) {
  std::vector<int32_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> benchmark = {1, 2, 3, 4, 5, 6};
  const int length = input.size();
  std::vector<int32_t> output(length);
  int relu_ok = Int32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, negative_inputVector_int32) {
  std::vector<int32_t> input = {-1, -2, -3, -4, -5, -6};
  std::vector<int32_t> benchmark = {0, 0, 0, 0, 0, 0};
  const int length = input.size();
  std::vector<int32_t> output(length);
  int relu_ok = Int32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, hybrid_inputVector_int32) {
  std::vector<int32_t> input = {1, -2, 3, -4, 5, -6};
  std::vector<int32_t> benchmark = {1, 0, 3, 0, 5, 0};
  const int length = input.size();
  std::vector<int32_t> output(length);
  int relu_ok = Int32Relu(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputScaler_relu6) {
  std::vector<float> input = {7.0f};
  std::vector<float> benchmark = {6.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu6(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputVector_relu6) {
  std::vector<float> input = {7.0f, 10.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {6.0f, 6.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu6(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, negative_inputVector_relu6) {
  std::vector<float> input = {-1.0f, -2.0f, -7.0f, -6.0f, -4.0f, -3.0f};
  std::vector<float> benchmark = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu6(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, hybrid_inputVector_relu6) {
  std::vector<float> input = {8.0f, -2.0f, 3.0f, -4.0f, 6.0f, -6.0f};
  std::vector<float> benchmark = {6.0f, 0.0f, 3.0f, 0.0f, 6.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu6(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, inputinf_relu6) {
  std::vector<float> input = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  // if inf input, output is inf
  std::vector<float> benchmark = {6.0f, 6.0f, 6.0f, 6.0f, 6.0f, 6.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu6(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, input_minusinf_relu6) {
  std::vector<float> input = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  // if -inf input, output is 0
  std::vector<float> benchmark = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = Fp32Relu6(input.data(), length, output.data());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputScaler_alpha) {
  std::vector<float> input = {1.0f};
  std::vector<float> benchmark = {1.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, positive_inputVector_alpha) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, negative_inputVector_alpha) {
  std::vector<float> input = {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f};
  std::vector<float> benchmark = {-0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);  // relu fp32 function execute success
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, hybrid_inputVector_alpha) {
  std::vector<float> input = {1.0f, -2.0f, 0.0f, -4.0f, 5.0f, -6.0f};
  std::vector<float> benchmark = {1.0f, -0.2f, 0.0f, -0.4f, 5.0f, -0.6f};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, inputinf_alpha) {
  std::vector<float> input = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  // if inf input, output is inf
  std::vector<float> benchmark = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);
  bool equality = vectors_are_all_inf(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, input_minusinf_alpha) {
  std::vector<float> input = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  // if -inf input, output is 0
  std::vector<float> benchmark = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);
  bool equality = vectors_are_all_inf(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkReluFp32Test, inputnan_alpha) {
  std::vector<float> input = {std::nanf(""), std::nanf(""), std::nanf(""), std::nanf(""), std::nanf(""), std::nanf("")};
  // if nan input, output is 0
  std::vector<float> benchmark = {std::nanf(""), std::nanf(""), std::nanf(""),
                                  std::nanf(""), std::nanf(""), std::nanf("")};
  const int length = input.size();
  std::vector<float> output(length);
  int relu_ok = LRelu(input.data(), length, output.data(), 0.1f);
  ASSERT_EQ(relu_ok, 0);
  bool equality = vectors_are_all_nan(output, benchmark);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
