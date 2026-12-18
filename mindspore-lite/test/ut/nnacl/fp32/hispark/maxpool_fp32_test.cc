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
#include "nnacl_c/fp32/pooling_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkMaxpoolFp32Test : public ::testing::Test {
 public:
  HiSparkMaxpoolFp32Test() {}
};

// benchmark torch
/* import torch
import torch.nn as nn
maxpool_layer = nn.MaxPool2d(kernel_size=2, stride=1)
input_data = torch.tensor([[[[1.0, 10.0], [20.0, -5.0]]]], dtype=torch.float32)
output = maxpool_layer(input_data)
print("MaxPool2d output:\n", output) */

TEST_F(HiSparkMaxpoolFp32Test, Batch1) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, Batch1NC4HW4ToNHWC) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * 4 * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok =
    MaxPoolingFromNC4HW4ToNHWC(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, Batch1NC4HW4ToNHWC_2) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 4, 1, 1, 2, 2, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * 4 * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f, 1.0f, 10.0f, 20.0f, -5.0f,
                                   1.0f, 10.0f, 20.0f, -5.0f, 1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f, 10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok =
    MaxPoolingFromNC4HW4ToNHWC(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, TestMaxPooling3D_NDHWC) {
  const PoolingParameter poolingParam = {
    {"", 92, 1, 0}, (PoolMode)(1), (RoundType)(2), (PadType)(2), (ActType)(0), 0, false, false, 2, 2, 2, 2, 0, 0, 0, 0};
  const Pooling3DParameter pooling_parameter_3d = {poolingParam, 1, 1, 1};
  PoolingComputeParam compute = {4, 4, 1, 1, 2, 2, 1, 1, 2, 2, -128, 127};
  Pooling3DComputeParam compute_3d = {compute, 1, 1, 1};
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f, 1.0f, 10.0f, 20.0f, -5.0f,
                                   1.0f, 10.0f, 20.0f, -5.0f, 1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f, 0.0f, 0.0f};
  std::vector<float> output(output_size);
  MaxPooling3D_NDHWC(input_vals.data(), output.data(), &pooling_parameter_3d, &compute_3d, 0, 2);
  bool equality = compare_arrays(output.data(), benchmark_vals.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, Batch4) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 4, 1, 2, 1, 4, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, Batch16) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 16, 1, 2, 1, 16, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, Channel3) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              1,
                                              1,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 4, 1, 3, 3, 3, 1, 3, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {-18.0f, 30.0f, 20.0f, 0.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  benchmark = {0, 30, 30, 20, 0, 30, 30, 20, 0, 0, 30, 30, 20, 0, 30, 30, 20, 0, 0, 30, 30, 20, 0, 30, 30, 20, 0};
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, H4W4) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 4, 1, 1, 2, 2, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, WinH6WinW6) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              6,
                                              6,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 1, 1, 1, 1, 6, 6, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark = {20.0f};
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, StrideH3StrideW3) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              3,
                                              3,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 1, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};

  std::vector<float> input(input_size);
  std::vector<float> benchmark = {10.0f};
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, Padding) {
  int thread_num = 1;
  PoolingParameter pooling_parameter{};
  pooling_parameter.op_parameter_.type_ = PrimType_MaxPoolFusion;
  pooling_parameter.op_parameter_.thread_num_ = thread_num;
  pooling_parameter.pool_mode_ = PoolMode_MaxPool;
  pooling_parameter.round_type_ = RoundType_Floor;
  pooling_parameter.pad_mode_ = Pad_valid;
  pooling_parameter.act_type_ = ActType_No;
  pooling_parameter.avg_mode_ = 0;
  pooling_parameter.global_ = false;
  pooling_parameter.window_w_ = 2;
  pooling_parameter.window_h_ = 2;
  pooling_parameter.stride_w_ = 2;
  pooling_parameter.stride_h_ = 2;
  pooling_parameter.pad_u_ = 1;
  pooling_parameter.pad_d_ = 1;
  pooling_parameter.pad_l_ = 1;
  pooling_parameter.pad_r_ = 1;

  PoolingComputeParam compute = {4, 1, 1, 1, 3, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};

  std::vector<float> input(input_size);
  std::vector<float> benchmark = {1.0f, 20.0f, -5.0f};

  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, RoundCeil) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(1),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {1.0f, 10.0f, 20.0f, -5.0f};
  std::vector<float> benchmark_vals = {10.0f, 20.0f};
  std::vector<float> input(input_size);
  std::vector<float> benchmark(output_size);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  for (size_t i = 0; i < output_size; ++i) {
    benchmark[i] = benchmark_vals[i % 2];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, inputinf) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {INFINITY, INFINITY, INFINITY, INFINITY};
  std::vector<float> input(input_size);
  std::vector<float> benchmark = {compute.maxf, compute.maxf};  // if inf input, maxmum output
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, input_minusinf) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  std::vector<float> input(input_size);
  std::vector<float> benchmark = {compute.minf, compute.minf};  // if -inf input, minimum output
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkMaxpoolFp32Test, input_nan) {
  int m0_thread_num = 1;
  const PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
                                              (PoolMode)(1),
                                              (RoundType)(2),
                                              (PadType)(2),
                                              (ActType)(0),
                                              0,
                                              false,
                                              false,
                                              2,
                                              2,
                                              2,
                                              2,
                                              0,
                                              0,
                                              0,
                                              0};
  PoolingComputeParam compute = {4, 1, 1, 1, 2, 1, 1, 1, 2, 2, -128, 127};
  size_t input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  size_t output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  std::vector<float> input_vals = {std::nanf(""), std::nanf(""), std::nanf(""), std::nanf("")};
  std::vector<float> input(input_size);
  std::vector<float> benchmark = {compute.minf, compute.minf};  // if nan input, minimum output
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = input_vals[i % 4];
  }
  std::vector<float> output(output_size);
  const int task_id = 0;
  int maxpool_ok = MaxPooling(input.data(), output.data(), &pooling_parameter, &compute, task_id, m0_thread_num);
  ASSERT_EQ(maxpool_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), output_size, 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
