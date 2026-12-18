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
#include "nnacl_c/int8/pooling_int8.h"
#include "nnacl_c/kernel/pooling.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkAvgPoolInt8Test : public ::testing::Test {
 public:
  HiSparkAvgPoolInt8Test() {}
};

static float get_cosine_similarity(const float *arr1, const float *arr2, size_t cmp_size) {
  if (arr1 == nullptr || arr2 == nullptr || cmp_size == 0) {
    return false;
  }
  float dot_product = 0.0f;
  float norm1 = 0.0f;
  float norm2 = 0.0f;
  for (size_t i = 0; i < cmp_size; ++i) {
    dot_product += arr1[i] * arr2[i];
    norm1 += arr1[i] * arr1[i];
    norm2 += arr2[i] * arr2[i];
  }
  norm1 = std::sqrt(norm1);
  norm2 = std::sqrt(norm2);
  if (norm1 == 0 && norm2 == 0) {
    return true;
  }
  float cosine_similarity = dot_product / (norm1 * norm2);
  return cosine_similarity;
}

TEST_F(HiSparkAvgPoolInt8Test, Testcase01) {
  std::vector<float> inputs = {
    0.582600,  1.313190, -0.370915, -0.756896, 1.664117, 0.949738, 0.334961, 0.303833, -0.053881,
    -0.086285, 0.787498, -0.163569, -0.277380, 1.579784, 0.383794, 2.059958, 0.983693, 0.760306,
    -0.977793, 0.340782, -0.148790, -0.899432, 1.154237, 0.082977, 3.624040,
  };
  std::vector<float> outputs(1 * 1 * 5 * 5, 0.0f);

  std::vector<int8_t> quant_inputs(1 * 1 * 5 * 5, 0);
  std::vector<int8_t> quant_outputs(1 * 1 * 5 * 5, 0);
  std::vector<float> golden = {
    0.795122, 0.518901, 0.128382, 0.116662, 0.191764, 0.634070, 0.384440, 0.212125, 0.265130,
    0.455106, 0.825380, 0.637671, 0.276662, 0.219240, 0.197734, 0.436560, 0.472947, 0.249203,
    0.741194, 0.838931, 0.498857, 0.651662, 0.183998, 0.830758, 0.767502,
  };
  DoQuantizeFp32ToInt8(inputs.data(), quant_inputs.data(), 0.01804640330374240875, -74, 25, -128, 127);
  const PoolingParameter pooling_parameter = {
    {"", 17, 1, 0}, (PoolMode)(2), (RoundType)(2), (PadType)(0), (ActType)(0), 0, false, false, 3, 3, 1, 1, 1, 1, 1, 1};
  PoolingComputeParam compute = {5, 5, 1, 1, 5, 5, 1, 1, 3, 3, -128, 127};
  static QuantArg quant_in = {0.01804640330374240875, -74};
  static QuantArg quant_out = {0.003289924236014485359, -128};
  static QuantArg *quant[2] = {&quant_in, &quant_out};
  static QuantArg **quant_addr = quant;
  AvgPoolingInt8(quant_inputs.data(), quant_outputs.data(), &pooling_parameter, &compute, quant_addr);
  DoDequantizeInt8ToFp32(quant_outputs.data(), outputs.data(), 0.003289924236014485359, -128, 25);

  for (auto iter = outputs.begin(); iter != outputs.end(); iter++) {
    printf("[%f]", *iter);
  }
  float sim = get_cosine_similarity(outputs.data(), golden.data(), 1 * 5 * 5);
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.9);
}

TEST_F(HiSparkAvgPoolInt8Test, Testcase02) {
  std::vector<float> inputs = {
    0.744843, 0.436691, -0.110400, -0.313407, 0.218604,  -0.874050, 1.013885,  -0.507570, 1.047308,
    0.276034, 0.464725, -0.420775, 0.415556,  -0.327645, 1.759318,  1.255108,  -1.435279, 0.821823,
    0.376969, 0.673390, 0.021351,  -0.477368, -0.141628, 0.259794,  -0.037570,
  };
  std::vector<float> outputs(1 * 1 * 4 * 4, 0.0f);

  std::vector<int8_t> quant_inputs(1 * 1 * 5 * 5, 0);
  std::vector<int8_t> quant_outputs(1 * 1 * 4 * 4, 0);
  std::vector<float> golden = {
    0.330342,  0.208152,  0.028983, 0.307135, 0.045946,  0.125274,  0.156912, 0.688754,
    -0.034055, -0.154669, 0.321676, 0.620508, -0.159047, -0.308113, 0.329240, 0.318146,
  };
  DoQuantizeFp32ToInt8(inputs.data(), quant_inputs.data(), 0.01252783089876174927, -13, 25, -128, 127);

  const PoolingParameter pooling_parameter = {
    {"", 17, 1, 0}, (PoolMode)(2), (RoundType)(2), (PadType)(0), (ActType)(0), 0, false, false, 2, 2, 1, 1, 0, 0, 0, 0};
  PoolingComputeParam compute = {5, 5, 1, 1, 4, 4, 1, 1, 2, 2, -128, 127};
  static QuantArg quant_in = {0.01252783089876174927, -13};
  static QuantArg quant_out = {0.003909280523657798767, -49};
  static QuantArg *quant[2] = {&quant_in, &quant_out};
  static QuantArg **quant_addr = quant;
  AvgPoolingInt8(quant_inputs.data(), quant_outputs.data(), &pooling_parameter, &compute, quant_addr);
  DoDequantizeInt8ToFp32(quant_outputs.data(), outputs.data(), 0.003909280523657798767, -49, 16);
  for (auto iter = outputs.begin(); iter != outputs.end(); iter++) {
    printf("[%f]", *iter);
  }
  float sim = get_cosine_similarity(outputs.data(), golden.data(), 1 * 4 * 4);
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.9);
}

TEST_F(HiSparkAvgPoolInt8Test, Testcase03) {
  int m0_thread_num = 1;
  PoolingParameter pooling_parameter = {{"", 92, m0_thread_num, 0},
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
  int input_size = compute.input_batch_ * compute.input_channel_ * compute.input_h_ * compute.input_w_;
  int output_size = compute.output_batch_ * compute.output_channel_ * compute.output_h_ * compute.output_w_;
  static QuantArg quant_in = {0.01252783089876174927, -13};
  static QuantArg quant_out = {0.003909280523657798767, -49};
  static QuantArg *quant[2] = {&quant_in, &quant_out};
  static QuantArg **quant_addr = quant;

  // allocate buffer
  std::vector<int8_t> input_data(input_size, 0);
  std::vector<int8_t> output_data(output_size, 0);
  std::vector<int8_t> benchmark(output_size, 0);
  input_data = {1, 10, 20, -5};
  benchmark = {12, 18};
  AvgPoolingOptInt8(input_data.data(), output_data.data(), &pooling_parameter, &compute, quant_addr, 0, 1);
  for (size_t i = 0; i < 2; i++) {
    std::cout << (int)output_data[i] << std::endl;
  }
  bool matmul_ok = compare_arrays(output_data.data(), benchmark.data(), benchmark.size(), 0.001, 0.99999);
  ASSERT_EQ(matmul_ok, true);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
