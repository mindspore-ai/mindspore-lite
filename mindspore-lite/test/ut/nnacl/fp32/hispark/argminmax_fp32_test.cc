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
#include <iostream>
#include <cmath>
#include "nnacl_c/fp32/arg_min_max_fp32.h"
#include "nnacl_c/fp32/softmax_fp32.h"
#include "nnacl_c/kernel/arg_min_max.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkArgMinMaxFp32Test : public ::testing::Test {
 public:
  HiSparkArgMinMaxFp32Test() {}
};

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {2, 0, 0, 2, 0, 1, 1, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, true, false, false, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_select_last_index) {
  std::vector<float> input = {2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56,
                              2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56};
  std::vector<int32_t> benchmark = {2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, true, false, true, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_no_select_last_index) {
  std::vector<float> input = {2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56,
                              2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56};
  std::vector<int32_t> benchmark = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, true, false, false, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_axis) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {1, 3, 3, 0, 1, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {2, 3, 1, true, true, false, false, {12, 4, 1}, {3, 1, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_keepdim) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {2, 0, 0, 2, 0, 1, 1, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, false, false, false, {12, 4, 1}, {4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_2d) {
  std::vector<float> input = {3.7454011, 9.507143, 7.3199396, 5.9865847, 1.5601864, 1.5599452};
  std::vector<int32_t> benchmark = {1, 0, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[2] = {2, 3};
    const ArgMinMaxComputeParam argminmax_compute = {0, 2, 1, true, true, false, false, {3, 1}, {3, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_4d) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452,  0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912,  1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386,  2.9214466, 3.6636183,
                              4.5607,    7.8517594, 1.9967378,  5.1423445, 5.9241457, 0.46450412, 6.0754485, 1.7052412,
                              0.6505159, 9.488855,  9.656321,   8.083974,  3.0461378, 0.97672117, 6.8423305, 4.401525,
                              1.2203823, 4.951769,  0.3438852,  9.093204,  2.5877998, 6.6252227,  3.1171107, 5.2006803,
                              5.467103,  1.8485446, 9.695847,   7.7513285, 9.394989,  8.948274};
  std::vector<int32_t> benchmark = {1, 0, 1, 2, 0, 2, 2, 2, 1, 1, 0, 1, 2, 2, 1, 0, 2, 1};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[4] = {2, 3, 3, 3};
    const ArgMinMaxComputeParam argminmax_compute = {3, 4, 1, true, false, false, false, {27, 9, 3, 1}, {9, 3, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_softmax) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452,  0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912,  1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386,  2.9214466, 3.6636183,
                              4.5607,    7.8517594, 1.9967378,  5.1423445, 5.9241457, 0.46450412, 6.0754485, 1.7052412,
                              0.6505159, 9.488855,  9.656321,   8.083974,  3.0461378, 0.97672117, 6.8423305, 4.401525,
                              1.2203823, 4.951769,  0.3438852,  9.093204,  2.5877998, 6.6252227,  3.1171107, 5.2006803,
                              5.467103,  1.8485446, 9.695847,   7.7513285, 9.394989,  8.948274};
  std::vector<int32_t> benchmark = {2, 0, 0, 2, 0, 1, 1, 2};
  std::vector<int32_t> output(benchmark.size());

  std::vector<float> softmax_output(32);
  {
    std::vector<float> sum_data(8, 0);
    int m0_thread_num = 1;
    SoftmaxParameter softmax_parameter = {{"", 138, m0_thread_num, 0}, 1};
    const int32_t input_shape[] = {2, 3, 4, 0, 1642010136};
    Softmax(input.data(), softmax_output.data(), sum_data.data(), softmax_parameter.axis_, 3, input_shape);
  }
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, false, false, false, {12, 4, 1}, {4, 1}, NULL};
    ArgMinMaxFp32(softmax_output.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_3d) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {1, 1, 2, 0, 1, 2, 0, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, false, true, false, false, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_3d_select_last_index) {
  std::vector<float> input = {2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56,
                              2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56};
  std::vector<int32_t> benchmark = {2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, false, true, false, true, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_3d_no_select_last_index) {
  std::vector<float> input = {2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56,
                              2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56, 2.56};
  std::vector<int32_t> benchmark = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, false, true, false, false, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_3d_axis) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {0, 2, 2, 2, 3, 1};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {2, 3, 1, false, true, false, false, {12, 4, 1}, {3, 1, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_3d_keepdim) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {1, 1, 2, 0, 1, 2, 0, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, false, false, false, false, {12, 4, 1}, {4, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_2d) {
  std::vector<float> input = {3.7454011, 9.507143, 7.3199396, 5.9865847, 1.5601864, 1.5599452};
  std::vector<int32_t> benchmark = {0, 1, 1};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[2] = {2, 3};
    const ArgMinMaxComputeParam argminmax_compute = {0, 2, 1, false, true, false, false, {3, 1}, {3, 1}, 0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_4d) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452,  0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912,  1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386,  2.9214466, 3.6636183,
                              4.5607,    7.8517594, 1.9967378,  5.1423445, 5.9241457, 0.46450412, 6.0754485, 1.7052412,
                              0.6505159, 9.488855,  9.656321,   8.083974,  3.0461378, 0.97672117, 6.8423305, 4.401525,
                              1.2203823, 4.951769,  0.3438852,  9.093204,  2.5877998, 6.6252227,  3.1171107, 5.2006803,
                              5.467103,  1.8485446, 9.695847,   7.7513285, 9.394989,  8.948274};
  std::vector<int32_t> benchmark = {0, 2, 0, 1, 2, 0, 1, 0, 2, 2, 2, 2, 1, 1, 0, 1, 1, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[4] = {2, 3, 3, 3};
    const ArgMinMaxComputeParam argminmax_compute = {3, 4, 1, false, true, false, false, {27, 9, 3, 1}, {9, 3, 1, 1},
                                                     0};
    ArgMinMaxFp32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_softmax) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452,  0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912,  1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386,  2.9214466, 3.6636183,
                              4.5607,    7.8517594, 1.9967378,  5.1423445, 5.9241457, 0.46450412, 6.0754485, 1.7052412,
                              0.6505159, 9.488855,  9.656321,   8.083974,  3.0461378, 0.97672117, 6.8423305, 4.401525,
                              1.2203823, 4.951769,  0.3438852,  9.093204,  2.5877998, 6.6252227,  3.1171107, 5.2006803,
                              5.467103,  1.8485446, 9.695847,   7.7513285, 9.394989,  8.948274};
  std::vector<int32_t> benchmark = {1, 1, 2, 0, 1, 2, 0, 0};
  std::vector<int32_t> output(benchmark.size());

  std::vector<float> softmax_output(32);
  {
    std::vector<float> sum_data(8, 0);
    int m0_thread_num = 1;
    SoftmaxParameter softmax_parameter = {{"", 138, m0_thread_num, 0}, 1};
    const int32_t input_shape[] = {2, 3, 4, 0, -1464830440};
    Softmax(input.data(), softmax_output.data(), sum_data.data(), softmax_parameter.axis_, 3, input_shape);
  }
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, false, false, false, false, {12, 4, 1}, {4, 1}, NULL};
    ArgMinMaxFp32(softmax_output.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_int) {
  std::vector<int32_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> benchmark = {2, 0, 0, 2, 0, 1, 1, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, true, false, false, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxInt32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_select_last_index_int) {
  std::vector<int32_t> input = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> benchmark = {2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, true, false, true, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxInt32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_no_select_last_index_int) {
  std::vector<int32_t> input = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> benchmark = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, true, false, false, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxInt32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_axis_int) {
  std::vector<int32_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> benchmark = {1, 3, 3, 0, 1, 0};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {2, 3, 1, true, true, false, false, {12, 4, 1}, {3, 1, 1}, 0};
    ArgMinMaxInt32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMax_3d_keepdim_int) {
  std::vector<int32_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> benchmark = {2, 0, 0, 2, 0, 1, 1, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, true, false, false, false, {12, 4, 1}, {4, 1}, 0};
    ArgMinMaxInt32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkArgMinMaxFp32Test, ArgMin_3d_select_last_index_int) {
  std::vector<int32_t> input = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> benchmark = {2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<int32_t> output(benchmark.size());
  {
    const int32_t in_shape[3] = {2, 3, 4};
    const ArgMinMaxComputeParam argminmax_compute = {1, 3, 1, false, true, false, true, {12, 4, 1}, {4, 4, 1}, 0};
    ArgMinMaxInt32(input.data(), output.data(), 0, in_shape, &argminmax_compute);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
