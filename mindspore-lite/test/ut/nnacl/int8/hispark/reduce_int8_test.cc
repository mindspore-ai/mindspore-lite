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
#include <vector>
#include "nnacl_c/int8/reduce_int8.h"
#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReduceInt8Test : public ::testing::Test {
 public:
  HiSparkReduceInt8Test() {}
};

// 1.ReduceSumInt8: input2x3x4_axis0
TEST_F(HiSparkReduceInt8Test, ReduceSumInt8_3D_axis0) {
  std::vector<int32_t> input = {-21,  50, 82,   -128, -64, 15, -31, 35,  125, 116, 69,  -65,
                                -109, 18, -119, -40,  110, 24, -43, 114, 127, -84, 115, -62};
  std::vector<int32_t> benchmark = {-121, 77, -28, -159, 55, 48, -65, 158, 261, 41, 193, -118};
  int outer_size = 1;
  int inner_size = 12;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0365046, -9, 0.0449912, -53, 1742410599, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceSumInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceSumInt8_3D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceSumInt8_3D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 2.ReduceSumInt8: input4x3x2x4_axis1
TEST_F(HiSparkReduceInt8Test, ReduceSumInt8_4D_axis1) {
  std::vector<int32_t> input = {12,  78,  37,  -27, 24,  -86, 118, 83,  11,  -36,  -120, -5,   -52,  111,  -53, 79,
                                115, 13,  78,  -42, 96,  46,  28,  -93, -93, -128, 113,  4,    -60,  -36,  -84, -44,
                                60,  -12, 64,  6,   72,  -8,  88,  -88, 91,  -22,  126,  40,   93,   -110, 103, 107,
                                74,  -65, 12,  0,   127, 101, -62, 106, -83, -63,  2,    -50,  -107, -39,  71,  73,
                                15,  -35, -12, -9,  119, 9,   -39, 20,  46,  10,   -42,  102,  -124, -107, -14, -117,
                                90,  -82, 82,  5,   85,  7,   -72, -63, 98,  -57,  53,   -122, 42,   54,   37,  -103};
  std::vector<int32_t> benchmark = {138, 55,   -5, -74, 68,  71, 93,  69,  58,  -162, 303, 50,  105, -154, 107, -25,
                                    6,   -163, 2,  -59, 139, 71, -30, 199, 234, -129, 93,  -15, 3,   -46,  -49, -283};
  int outer_size = 4;
  int inner_size = 8;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0390144, 0, 0.115551, -1, 1450142391, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceSumInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceSumInt8_4D_axis1 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceSumInt8_4D_axis1 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 3.ReduceSumLastAxis: input2x3_axis0
TEST_F(HiSparkReduceInt8Test, ReduceSumLastAxis_2D_axis0) {
  std::vector<int32_t> input = {127, 50, 37, -128, -86, -28};
  std::vector<int8_t> benchmark = {95, -18, 127};
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;

  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.029828, -35, 0.0092322, -128, 1734559215, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceSumLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, 0, 1);
  std::cout << "ReduceSumLastAxis_2D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int8_t value) { std::cout << static_cast<int>(value) << " "; });
  std::cout << "\nReduceSumLastAxis_2D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int8_t value) { std::cout << static_cast<int>(value) << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 4.ReduceMeanInt8: input3x4_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMeanInt8_2D_axis0) {
  std::vector<int32_t> input = {-45, 121, 115, 77, 127, 56, -35, 115, -128, 67, -98, 69};
  std::vector<int32_t> benchmark = {-16, 82, -6, 87};
  int outer_size = 1;
  int inner_size = 4;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0345191, 6, 0.00417862, -128, 1108757552, 4, 0, 1431655765,
                                    0,         1, 0,          0,    0,          0, 0, 0};
  ReduceMeanInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMeanInt8_2D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMeanInt8_2D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 5.ReduceMeanInt8: input3x5x7x2_axis2
TEST_F(HiSparkReduceInt8Test, ReduceMeanInt8_4D_axis2) {
  std::vector<int32_t> input = {
    77,   -25,  84,   -44,  26,   56,   -111, 90,  -39,  123, -101, 15,  -59,  -57,  -43,  -64, -119, 37,   -54,  -84,
    47,   23,   -109, 3,    44,   -48,  62,   -64, -22,  -85, -4,   -54, 17,   52,   -22,  -42, -64,  -63,  -116, 9,
    -83,  -119, 112,  -81,  -127, -75,  -42,  41,  -89,  -69, -71,  73,  100,  -12,  25,   39,  -109, -12,  50,   6,
    -69,  75,   41,   -72,  30,   -51,  64,   24,  66,   126, 98,   65,  -76,  58,   25,   -98, -96,  -92,  72,   26,
    46,   -124, 110,  -119, -14,  -70,  -76,  4,   -119, -4,  120,  -91, -121, -58,  -52,  13,  -70,  68,   -88,  -56,
    23,   106,  47,   73,   -117, 70,   -101, -65, 102,  66,  -32,  -24, 29,   75,   83,   -88, -106, 26,   117,  -40,
    57,   104,  -84,  -54,  -71,  63,   71,   -3,  111,  24,  -31,  -89, -111, -121, -105, 25,  -103, 35,   -19,  -102,
    -114, -19,  -113, -44,  -45,  -9,   -41,  -97, -128, 79,  0,    48,  -68,  54,   -15,  50,  -8,   -19,  111,  9,
    -100, 12,   22,   -114, 87,   -18,  -85,  77,  2,    -16, -76,  23,  -56,  -101, -122, -60, 46,   -122, -121, -17,
    -30,  111,  -39,  -107, -8,   73,   111,  123, 67,   68,  -58,  4,   44,   -125, 106,  -94, 94,   94,   106,  127,
    15,   -92,  114,  64,   69,   -111, 67,   12,  -68,  73};
  std::vector<int32_t> benchmark = {-18, 23, -25, -28, -42, -43, -13, -12, 11, 14,  26,  -41, -48, -20, -24,
                                    24,  4,  12,  -27, -33, -73, 2,   2,   -1, -51, -26, 32,  -8,  57,  24};
  int outer_size = 15;
  int inner_size = 2;
  int axis_size = 7;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0382788, 0, 0.0124631, 3, 1648925916, 2, 0, 1227133513, 0, 2, 0, 0, 0, 0, 0, 0};
  ReduceMeanInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMeanInt8_4D_axis2 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMeanInt8_4D_axis2 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 6.ReduceMeanLastAxis: input3x5x6_axis1
TEST_F(HiSparkReduceInt8Test, ReduceMeanLastAxis_3D_axis1) {
  std::vector<int32_t> input = {36,  62,   50,  -91,  -65, 57,  -18,  -56,  31,   -19,  -128, 110,  17,   41,  85,
                                -40, -39,  -23, 47,   -73, 110, -76,  -36,  -32,  -49,  48,   -60,  85,   -36, -23,
                                29,  -80,  100, -120, -17, -97, -92,  -108, -110, -34,  44,   -111, -80,  -53, -16,
                                127, -124, -71, -37,  -92, 61,  17,   -118, 108,  58,   3,    64,   -123, -52, 83,
                                -49, 100,  -78, 40,   -76, 5,   -118, 44,   28,   -121, 75,   -21,  11,   97,  -2,
                                -58, 90,   78,  -6,   -33, -76, 74,   53,   66,   118,  -83,  -121, 0,    -11, -48};
  std::vector<int8_t> benchmark = {42, 37, 126, -40, -117, 67, -33, -128, 72, -38, -101, -17, 4, 84, -91, -5, 86, 63};
  int outer_size = 3;
  int inner_size = 6;
  int axis_size = 5;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.0389773, -1, 0.0166848, 23, 1254184443, 2, 0, 1717986918, 0, 2, 0, 0, 0, 0, 0, 0};
  ReduceMeanLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMeanLastAxis_3D_axis1 output:\n";
  std::for_each(output.begin(), output.end(), [](int8_t value) { std::cout << static_cast<int>(value) << " "; });
  std::cout << "\nReduceMeanLastAxis_3D_axis1 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int8_t value) { std::cout << static_cast<int>(value) << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 7.ReduceMeanLastAxis: input3x5x6x3_axis1
TEST_F(HiSparkReduceInt8Test, ReduceMeanLastAxis_4D_axis1) {
  std::vector<int32_t> input = {
    -114, -98,  -26,  -35, -41, -36,  -71,  11,   125,  86,   -119, -38,  43,   -116, 88,   -60, -31,  20,   -99, -58,
    111,  -104, 112,  119, -51, 76,   98,   43,   -53,  101,  -76,  -18,  116,  -29,  11,   38,  80,   -75,  83,  -11,
    -100, -57,  -110, 6,   -50, -71,  124,  53,   96,   46,   93,   115,  -36,  68,   -18,  -89, 65,   -89,  75,  116,
    73,   -78,  -1,   -20, 116, -119, 7,    -16,  99,   101,  -46,  8,    14,   -35,  -47,  -89, -12,  58,   -13, -13,
    14,   -70,  43,   104, 23,  70,   -113, -103, -58,  18,   -127, 35,   35,   -6,   45,   106, 66,   80,   123, -53,
    70,   -8,   76,   -56, 27,  25,   26,   -39,  116,  -83,  76,   78,   -104, -24,  -31,  28,  104,  -54,  118, -38,
    0,    -55,  -55,  -49, 121, -108, -99,  -102, -94,  88,   54,   46,   7,    -17,  112,  -10, -38,  64,   -23, -126,
    -128, -38,  127,  23,  92,  -126, 15,   113,  81,   -36,  -102, 111,  10,   113,  -103, -55, 88,   -26,  49,  -51,
    -74,  62,   -120, -27, -92, 58,   82,   -16,  67,   -10,  10,   -109, 29,   -58,  -118, -88, -118, 16,   12,  104,
    -61,  -118, 59,   -14, -99, 115,  -66,  -36,  10,   -123, -81,  -84,  -78,  -52,  -68,  -79, 56,   -61,  54,  -99,
    54,   -15,  -65,  -95, 124, -19,  -99,  42,   -103, 51,   35,   -20,  105,  -42,  -9,   -32, 25,   -127, 31,  -82,
    -21,  51,   -102, 6,   -80, -22,  -75,  -10,  54,   -19,  -33,  71,   -66,  126,  -69,  -12, 120,  67,   110, -110,
    89,   124,  17,   -65, 91,  89,   48,   99,   25,   8,    38,   40,   -45,  109,  -81,  99,  -18,  -8,   110, 42,
    -38,  96,   -105, -15, 8,   -91,  91,   34,   -46,  72};
  std::vector<int8_t> benchmark = {-51, -128, 65,  -119, 11,  70,   -63, 1,   65,  -13, 38,  35, 33,  -13,
                                   101, 8,    -58, 54,   -51, -110, -22, 117, 56,  26,  3,   69, 127, -42,
                                   26,  -35,  8,   -126, -81, -37,  76,  15,  -35, -90, 65,  19, -35, -19,
                                   54,  42,   -69, -28,  -99, 10,   24,  -31, 42,  -5,  -12, 51};
  int outer_size = 3;
  int inner_size = 18;
  int axis_size = 5;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.0391458, 0, 0.0219487, -1, 1915030656, 1, 0, 1717986918, 0, 2, 0, 0, 0, 0, 0, 0};
  ReduceMeanLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMeanLastAxis_4D_axis1 output:\n";
  std::for_each(output.begin(), output.end(), [](int8_t value) { std::cout << static_cast<int>(value) << " "; });
  std::cout << "\nReduceMeanLastAxis_4D_axis1 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int8_t value) { std::cout << static_cast<int>(value) << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 8.ReduceMeanHW: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanHW_4D_axis12_case1) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  std::vector<int8_t> benchmark = {127, 109, 104, 106};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  int32_t bias = 70;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  ReduceMeanHW(n, plane, count, c, input.data(), output.data(), quant_param, bias);
  std::cout << "ReduceMeanHW_4D_axis12_case1 output:\n";
  std::for_each(output.begin(), output.end(), [](int8_t value) { std::cout << static_cast<int32_t>(value) << " "; });
  std::cout << "\nReduceMeanHW_4D_axis12_case1 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(),
                [](int8_t value) { std::cout << static_cast<int32_t>(value) << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 9.ReduceMeanHW: input4x3x2x4_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanHW_4D_axis12_case2) {
  std::vector<int8_t> input = {-12, 21,   -37,  -76, -60,  -15,  110, 108, 96,  96,   -55, -55,  -60, 69,  39,   121,
                               50,  -80,  48,   111, -118, -103, 77,  32,  -72, -47,  94,  -111, -89, 22,  0,    -76,
                               92,  -72,  -84,  -94, -26,  116,  2,   3,   32,  -25,  38,  36,   19,  71,  122,  64,
                               21,  -74,  -20,  -21, 120,  -69,  68,  -42, -23, -123, -88, 95,   -50, 120, 91,   50,
                               -29, 119,  42,   98,  103,  90,   -97, 69,  -54, 52,   78,  116,  -34, -63, -118, 109,
                               127, -109, -109, 38,  -26,  54,   107, 20,  -91, -102, -8,  100,  -13, -83, 125,  21};
  std::vector<int8_t> benchmark = {6, 116, 79, 58, 1, -6, 70, 127, 37, 21, 116, 117, 69, 33, 38, 80};
  int n = 4;
  int plane = 6;
  int count = 4;
  int c = 4;
  int32_t bias = 47;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const QuantMulArg quant_param = {1958570054, 0, 2};
  ReduceMeanHW(n, plane, count, c, input.data(), output.data(), quant_param, bias);
  std::cout << "ReduceMeanHW_4D_axis12_case2 output:\n";
  std::for_each(output.begin(), output.end(), [](int8_t value) { std::cout << static_cast<int32_t>(value) << " "; });
  std::cout << "\nReduceMeanHW_4D_axis12_case2 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(),
                [](int8_t value) { std::cout << static_cast<int32_t>(value) << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 10.ReduceMaxInt8: input2x2x3x4
TEST_F(HiSparkReduceInt8Test, ReduceMaxInt8_4D_axis0) {
  std::vector<int32_t> input = {61, -122, -81, -105, 84,  -94, 15,  56,   19, -51, 13,  11,  60,  108, 73, -99,
                                49, 40,   -80, 107,  -33, -18, 124, -128, 74, 8,   -3,  60,  -29, 15,  92, 99,
                                68, -31,  21,  38,   37,  -42, 34,  68,   71, 2,   127, -58, -75, 2,   28, -94};
  std::vector<int32_t> benchmark = {74, 8,   -3, 60, 84, 15, 92,  99,  68,  -31, 21,  38,
                                    60, 108, 73, 68, 71, 40, 127, 107, -33, 2,   124, -94};
  int outer_size = 1;
  int inner_size = 24;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0037853, -128, 0.0037853, -128, 1073741824, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMaxInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMaxInt8_4D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMaxInt8_4D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 11.ReduceMaxInt8: input2x3x4_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMaxInt8_3D_axis0) {
  std::vector<int32_t> input = {74, 8,   -3, 60, 84, 15, 92,  99,  68,  -31, 21,  38,
                                60, 108, 73, 68, 71, 40, 127, 107, -33, 2,   124, -94};
  std::vector<int32_t> benchmark = {74, 108, 73, 68, 84, 40, 127, 107, 68, 2, 124, 38};
  int outer_size = 1;
  int inner_size = 12;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0037853, -128, 0.0037853, -128, 1073741824, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMaxInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMaxInt8_3D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMaxInt8_3D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 12.ReduceMaxInt8: input2x3x4x5_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMaxInt8_4D_axis0_) {
  std::vector<int32_t> input = {
    75,  -64, -116, -54, -11, 5,  -66,  66,  4,   -10, -14, -76, -108, -42,  9,   27,   -87,  108, -21, 98,
    50,  13,  0,    -4,  32,  69, 59,   112, 63,  -61, -30, -54, -124, -124, -86, -96,  71,   54,  1,   -38,
    -29, 51,  -95,  -28, 84,  23, 11,   46,  126, -30, -44, 57,  -55,  -24,  -76, -75,  59,   -89, -40, 113,
    30,  -29, 36,   -41, -4,  36, 118,  -98, 127, 53,  -10, -20, -84,  -15,  -62, 71,   -102, -25, -89, 76,
    7,   -85, -81,  4,   32,  69, -102, 14,  -62, 121, -45, -63, 121,  -122, 92,  90,   109,  -96, -70, -22,
    66,  -29, -34,  93,  -80, 14, 30,   38,  57,  0,   114, 61,  1,    -9,   2,   -110, 24,   -41, -32, -44};
  std::vector<int32_t> benchmark = {75,  -29, 36,  -41,  -4, 36,  118, 66, 127, 53,  -10, -20, -84, -15, 9,
                                    71,  -87, 108, -21,  98, 50,  13,  0,  4,   32,  69,  59,  112, 63,  121,
                                    -30, -54, 121, -122, 92, 90,  109, 54, 1,   -22, 66,  51,  -34, 93,  84,
                                    23,  30,  46,  126,  0,  114, 61,  1,  -9,  2,   -75, 59,  -41, -32, 113};
  int outer_size = 1;
  int inner_size = 60;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.00388088, -128, 0.00388088, -128, 1073741824, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMaxInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMaxInt8_4D_axis0_ output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMaxInt8_4D_axis0_ benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 13.ReduceMaxLastAxis: input3x4_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMaxLastAxis_2D_axis0) {
  std::vector<int32_t> input = {74, 108, 73, 68, 84, 40, 127, 107, 68, 2, 124, 38};
  std::vector<int8_t> benchmark = {84, 108, 127, 107};
  int outer_size = 1;
  int inner_size = 4;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.0037853, -128, 0.0037853, -128, 1073741824, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMaxLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMaxLastAxis_2D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMaxLastAxis_2D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 14.ReduceMaxLastAxis: input3x4x5_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMaxLastAxis_3D_axis0) {
  std::vector<int32_t> input = {75,  -29, 36,  -41,  -4, 36,  118, 66, 127, 53,  -10, -20, -84, -15, 9,
                                71,  -87, 108, -21,  98, 50,  13,  0,  4,   32,  69,  59,  112, 63,  121,
                                -30, -54, 121, -122, 92, 90,  109, 54, 1,   -22, 66,  51,  -34, 93,  84,
                                23,  30,  46,  126,  0,  114, 61,  1,  -9,  2,   -75, 59,  -41, -32, 113};
  std::vector<int8_t> benchmark = {75,  51, 36,  93, 84, 69, 118, 112, 127, 121,
                                   114, 61, 121, -9, 92, 90, 109, 108, 1,   113};
  int outer_size = 1;
  int inner_size = 20;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.0037853, -128, 0.0037853, -128, 1073741824, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMaxLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMaxLastAxis_3D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMaxLastAxis_3D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 15.ReduceMinInt8: input4x3x3x2
TEST_F(HiSparkReduceInt8Test, ReduceMinInt8_4D_axis0) {
  std::vector<int32_t> input = {23,  -88, -127, -45, 75,  -55,  33,  -70,  102,  43,  -103, 127, 76,  -94, -105,
                                92,  32,  -125, -6,  -38, -105, -88, -9,   -120, 126, -48,  126, 69,  14,  -81,
                                101, -76, 92,   -41, 118, -118, 41,  -98,  -37,  -77, 55,   84,  -20, -70, 67,
                                -59, 0,   -16,  3,   -36, -50,  76,  19,   -18,  31,  -2,   -76, 110, 60,  25,
                                11,  91,  49,   117, 124, 76,   -39, -127, 33,   38,  87,   18};
  std::vector<int32_t> benchmark = {-6,  -98,  -127, -88, -9,   -120, -20, -70, 49,
                                    -59, -103, -81,  -39, -127, -105, -41, 19,  -125};
  int outer_size = 1;
  int inner_size = 18;
  int axis_size = 4;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.00388129, -128, 2.21442e-05, -128, 1470302793, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMinInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMinInt8_4D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMinInt8_4D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 16.ReduceMinInt8: input3x3x2
TEST_F(HiSparkReduceInt8Test, ReduceMinInt8_3D_axis0) {
  std::vector<int32_t> input = {-6,  -98,  -127, -88, -9,   -120, -20, -70, 49,
                                -59, -103, -81,  -39, -127, -105, -41, 19,  -125};
  std::vector<int32_t> benchmark = {-39, -127, -127, -88, -103, -125};
  int outer_size = 1;
  int inner_size = 6;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.00388129, -128, 2.21442e-05, -128, 1470302793, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMinInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMinInt8_3D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMinInt8_3D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 17.ReduceMinLastAxis: input3x2_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMinLastAxis_2D_axis0) {
  std::vector<int32_t> input = {-39, -127, -127, -88, -103, -125};
  std::vector<int8_t> benchmark = {47, 47};
  int outer_size = 1;
  int inner_size = 2;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.00388129, -128, 2.21442e-05, -128, 1470302793, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMinLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMinLastAxis_2D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMinLastAxis_2D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 18.ReduceMinLastAxis: input5x6_axis0
TEST_F(HiSparkReduceInt8Test, ReduceMinLastAxis_2D_axis0_) {
  std::vector<int32_t> input = {-45,  -62,  -75,  -78, -9,   -122, -127, -64,  -74, -73, -25, -95, -66, -107, -59,
                                -126, -104, -121, -28, -115, -111, -119, -100, -97, -58, -14, -1,  -95, -104, -5};
  std::vector<int8_t> benchmark = {-117, 11, 53, -107, 127, -64};
  int outer_size = 1;
  int inner_size = 6;
  int axis_size = 5;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.00390673, -128, 0.000366468, -128, 1430826112, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  ReduceMinLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMinLastAxis_2D_axis0_ output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMinLastAxis_2D_axis0_ benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 19.ReduceMean: input3x5_axis011
TEST_F(HiSparkReduceInt8Test, ReduceMean_2D_axis011) {
  std::vector<int32_t> input = {-111, -94, -77, -60, -43, -26, -9, 8, 25, 42, 59, 76, 93, 110, 127};
  std::vector<int8_t> benchmark = {127};
  int task_id = 0;
  int thread_num = 1;
  const int in_shape = 3 * 5;
  const int out_shape = 1;
  std::vector<int8_t> output(out_shape, 0);
  std::vector<int32_t> tmp_output1(in_shape, 0);
  const ReduceQuantArg quant_arg_0 = {0.0588235, -128, 0.0313726, -128, 2013265808, 1, 0, 1431655765,
                                      0,         1,    0,         0,    0,          0, 0, 0};
  const ReduceQuantArg quant_arg_1 = {0.0588235, -128, 0.0313726, -128, 2013265808, 1, 0, 1717986918,
                                      0,         2,    0,         0,    0,          0, 0, 0};
  ReduceMeanInt8(1, 5, 3, input.data(), tmp_output1.data(), &quant_arg_0, task_id, thread_num);
  ReduceMeanLastAxis(1, 1, 5, tmp_output1.data(), output.data(), &quant_arg_1, task_id, thread_num);
  std::cout << "ReduceMean_2D_axis011 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMean_2D_axis011 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}
// 20.ReduceMeanN: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanN_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanN(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 21.ReduceMeanH: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanH_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanH(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 22.ReduceMeanW: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanW_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanW(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 23.ReduceMeanC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 24.ReduceMeanNH: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNH_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNH(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 25.ReduceMeanNW: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNW_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNW(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 26.ReduceMeanNC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 27.ReduceMeanHC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanHC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanHC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 28.ReduceMeanWC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanWC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanWC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 29.ReduceMeanNHW: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNHW_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNHW(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 30.ReduceMeanNHC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNHC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNHC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 31.ReduceMeanNWC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNWC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNWC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 32.ReduceMeanHWC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanHWC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanHWC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 33.ReduceMeanNHWC: input2x2x2x2_axis12
TEST_F(HiSparkReduceInt8Test, ReduceMeanNHWC_4D) {
  std::vector<int8_t> input = {67, 75, 36, -32, 103, -81, 74, 3, 92, -9, 127, -123, 119, -75, 38, 11};
  int n = 2;
  int plane = 4;
  int count = 2;
  int c = 2;
  const int out_shape = 2 * 1 * 1 * 2;
  std::vector<int8_t> output(out_shape, 0);
  const QuantMulArg quant_param = {1664471425, 0, 1};
  int ret = ReduceMeanNHWC(n, plane, count, c, input.data(), output.data(), quant_param);
  ASSERT_EQ(ret, 0);
}

// 34.ReduceProdInt8: input2x2_axis0
TEST_F(HiSparkReduceInt8Test, ReduceProdInt8_2D_axis0) {
  std::vector<int32_t> input = {31, 88, 100, 127};
  std::vector<int32_t> benchmark = {-22, 33};
  int outer_size = 1;
  int inner_size = 2;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.00292354, -128, 0.000572823, -128, 1370025603, 3, 0, 0,
                                    0,          0,    1607233536,  0,    8,          0, 0, 0};
  ReduceProdInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceMeanInt8_2D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceMeanInt8_2D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 35.ReduceProdLastAxis: input1x2_axis1
TEST_F(HiSparkReduceInt8Test, ReduceProdLastAxis_2D_axis1) {
  std::vector<int32_t> input = {-22, 33};
  std::vector<int8_t> benchmark = {127};
  int outer_size = 1;
  int inner_size = 1;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.00292354, -128, 0.000572823, -128, 1370025603, 3, 0, 0,
                                    0,          0,    1607233536,  0,    8,          0, 0, 0};
  ReduceProdLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceProdLastAxis_2D_axis1 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceProdLastAxis_2D_axis1 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 36.ReduceSumSquareInt8: input2x2_axis0
TEST_F(HiSparkReduceInt8Test, ReduceSumSquareInt8_2D_axis0) {
  std::vector<int32_t> input = {0, 81, 3, 127};
  std::vector<int32_t> benchmark = {-55, 107};
  int outer_size = 1;
  int inner_size = 2;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int32_t> output(length);
  const ReduceQuantArg quant_arg = {0.0021636, -128, 0.00260924, -128, 1780704170, 0,          0, 0,
                                    0,         0,    0,          0,    0,          1189449856, 0, 8};
  ReduceSumSquareInt8(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id, thread_num);
  std::cout << "ReduceSumSquareInt8_2D_axis0 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceSumSquareInt8_2D_axis0 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}

// 37.ReduceSumSquareLastAxis: input1x2_axis1
TEST_F(HiSparkReduceInt8Test, ReduceSumSquareLastAxis_2D_axis1) {
  std::vector<int32_t> input = {-55, 107};
  std::vector<int8_t> benchmark = {-19};
  int outer_size = 1;
  int inner_size = 1;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  const int length = static_cast<int>(benchmark.size());
  std::vector<int8_t> output(length);
  const ReduceQuantArg quant_arg = {0.0021636, -128, 0.00260924, -128, 1780704170, 0,          0, 0,
                                    0,         0,    0,          0,    0,          1972595526, 0, 9};
  ReduceSumSquareLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), &quant_arg, task_id,
                          thread_num);
  std::cout << "ReduceSumSquareLastAxis_2D_axis1 output:\n";
  std::for_each(output.begin(), output.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << "\nReduceSumSquareLastAxis_2D_axis1 benchmark data:\n";
  std::for_each(benchmark.begin(), benchmark.end(), [](int32_t value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.999999);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
