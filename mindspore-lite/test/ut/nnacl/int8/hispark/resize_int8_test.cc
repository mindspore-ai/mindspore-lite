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
#include <vector>
#include <cmath>
#include "nnacl_c/int8/resize_int8.h"
#include "nnacl_c/errorcode.h"
#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkResizeInt8Test : public ::testing::Test {
 public:
  HiSparkResizeInt8Test() {}
};

// 1.resize_bilinear:input2x5x4x2_output2x6x8x2_align-corners
TEST_F(HiSparkResizeInt8Test, Resize_Bilinear_align_corners) {
  std::vector<int8_t> input = {-53,  124, -122, 116,  65,   79,   18,  63,  -89,  83, 33,  117, -102, -6,  -100, 31,
                               -121, 66,  50,   -40,  45,   -16,  -20, 19,  14,   63, 95,  103, -128, 45,  127,  -65,
                               -39,  -26, -83,  -115, -105, -116, -52, -72, -110, 66, 110, 114, -108, 84,  103,  -125,
                               -47,  106, 72,   74,   -74,  -78,  62,  -41, -124, 53, 30,  69,  125,  -86, -38,  17,
                               118,  -54, 122,  -115, -79,  -99,  115, -27, 46,   71, -18, -11, -81,  122, -102, -47};
  std::vector<int8_t> benchmark = {
    -53, 124, -82, 120, -112, 117,  -68, 105,  11,  89,   58,   76,   38,   69,  18,  63,  -81,  91,  -45, 102,
    -9,  113, -18, 86,  -48,  41,   -69, 14,   -73, 26,   -76,  37,   -108, 72,  -43, 51,  21,   29,  26,  12,
    2,   -2,  -19, -6,  -35,  8,    -51, 23,   -66, 64,   -9,   44,   48,   24,  41,  14,  2,    10,  -15, 5,
    11,  -4,  38,  -14, 3,    45,   27,  51,   51,  57,   7,    46,   -71,  26,  -92, 1,   0,    -32, 91,  -66,
    -39, -26, -57, -64, -76,  -102, -89, -115, -98, -115, -97,  -109, -74,  -90, -52, -72, -110, 66,  -15, 86,
    78,  107, 47,  105, -45,  92,   -77, 54,   12,  -35,  103,  -125, -59,  98,  0,   91,  59,   84,  33,  45,
    -34, -9,  -59, -47, 5,    -52,  70,  -57,  -93, 74,   -33,  72,   26,   71,  46,  27,  45,   -38, 39,  -71,
    20,  -39, 1,   -6,  -27,  10,   13,  3,    53,  -2,   60,   -29,  50,   -66, 40,  -78, 31,   -39, 23,  0,
    103, -28, 99,  -56, 95,   -84,  44,  -82,  -29, -66,  -57,  -51,  6,    -41, 71,  -31, 46,   71,  18,  35,
    -8,  0,   -35, 26,  -63,  84,   -84, 97,   -93, 25,   -102, -47};
  const int out_shape = 2 * 6 * 8 * 2;
  std::vector<int8_t> output(out_shape, 0.0f);
  float x_axis_index[8] = {0, 0.428571, 0.857143, 1.28571, 1.71429, 2.14286, 2.57143, 3};
  int32_t x_axis_lower[8] = {0, 0, 0, 1, 1, 2, 2, 3};
  int32_t x_axis_upper[8] = {1, 1, 1, 2, 2, 3, 3, 3};
  float y_axis_index[6] = {0, 0.8, 1.6, 2.4, 3.2, 4};
  int32_t y_axis_lower[6] = {0, 0, 1, 2, 3, 4};
  int32_t y_axis_upper[6] = {1, 1, 2, 3, 4, 4};
  const ResizeFloatScaleQuantArg resize_float_quant = {0.428571,     0.8,          x_axis_index, x_axis_lower,
                                                       x_axis_upper, y_axis_index, y_axis_lower, y_axis_upper};
  ResizeBilinearWithFloatScaleInt8(input.data(), output.data(), 2, 5, 4, 6, 8, 2, 0, 48, resize_float_quant);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 2.resize_bilinear:input2x5x4x2_output2x6x8x2_half-pixel
TEST_F(HiSparkResizeInt8Test, Resize_Bilinear_half_pixel) {
  std::vector<int8_t> input = {-40,  -51, 38,   126,  -13,  -9,   65,  -2,   -77, 49,  55,  6,    92,   -17, -12,  113,
                               -101, 114, -121, 43,   57,   -112, -45, 101,  38,  127, -9,  -78,  51,   -51, 118,  -18,
                               82,   90,  97,   -36,  13,   9,    114, -127, 117, -84, 16,  -39,  10,   -30, -107, -52,
                               -47,  -67, 70,   84,   86,   -46,  64,  14,   107, -43, 39,  20,   56,   105, -127, -118,
                               -5,   -58, 37,   -115, -127, 110,  -3,  4,    -2,  52,  -45, -110, -126, -19, -21,  81};
  std::vector<int8_t> benchmark = {
    -39,  -50, -20, -6,  18,  81,  25,  92,   0,    24,  6,   -7,  45,  -3,  65,  -1,  -67, 24,  -38, 27,  21,  33,
    54,   23,  62,  -2,  51,  9,   21,  59,   7,    84,  -90, 86,  -80, 72,  -58, 42,  -17, 2,   41,  -47, 45,  -27,
    -5,   61,  -31, 106, -43, 119, -50, 87,   -66,  24,  -42, -27, 22,  -66, 46,  -52, 30,  16,  22,  51,  49,  117,
    41,   71,  25,  -21, 23,  -59, 35,  -43,  60,   -38, 98,  -42, 117, -45, 82,  89,  85,  58,  93,  -4,  76,  -24,
    34,   -2,  38,  -25, 88,  -93, 114, -126, 116,  -83, 91,  -72, 41,  -50, 14,  -36, 11,  -32, -19, -35, -77, -46,
    -106, -51, -6,  -71, 9,   -40, 40,  22,   59,   29,  64,  -18, 55,  -32, 32,  -12, 21,  -2,  42,  -53, 45,  -28,
    49,   21,  56,  45,  64,  43,  39,  15,   -18,  -36, -47, -62, 60,  -49, 54,  -46, 43,  -39, 23,  0,   -5,  71,
    -34,  63,  -61, -23, -75, -67, -4,  -30,  0,    -51, 11,  -92, -19, -65, -90, 29,  -96, 64,  -37, 36,  -7,  23,
    -2,   52,  -12, 11,  -34, -69, -65, -87,  -105, -41, -99, 6,   -47, 56,  -21, 81};
  const int out_shape = 2 * 6 * 8 * 2;
  std::vector<int8_t> output(out_shape, 0.0f);
  float x_axis_index[8] = {-0.25, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25};
  int32_t x_axis_lower[8] = {0, 0, 0, 1, 1, 2, 2, 3};
  int32_t x_axis_upper[8] = {0, 1, 1, 2, 2, 3, 3, 3};
  float y_axis_index[6] = {-0.0833333, 0.75, 1.58333, 2.41667, 3.25, 4.08333};
  int32_t y_axis_lower[6] = {0, 0, 1, 2, 3, 4};
  int32_t y_axis_upper[6] = {0, 1, 2, 3, 4, 4};
  const ResizeFloatScaleQuantArg resize_float_quant = {0.5,          0.833333,     x_axis_index, x_axis_lower,
                                                       x_axis_upper, y_axis_index, y_axis_lower, y_axis_upper};
  ResizeBilinearWithFloatScaleInt8(input.data(), output.data(), 2, 5, 4, 6, 8, 2, 0, 48, resize_float_quant);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 3.resize_nearest_neighbor:input1x4x4x1_output1x8x8x1_align-corners
TEST_F(HiSparkResizeInt8Test, Resize_Nearest_Neighbor_align_corners) {
  int m0_thread_num = 1;
  std::vector<int8_t> input = {-46, 5, 127, 127, -78, 91, -33, -122, -93, 34, 107, -19, -49, -40, -86, -78};
  std::vector<int8_t> benchmark = {-46, -46, 5,   5,   127, 127, 127,  127,  -46, -46, 5,   5,   127, 127, 127,  127,
                                   -78, -78, 91,  91,  -33, -33, -122, -122, -78, -78, 91,  91,  -33, -33, -122, -122,
                                   -93, -93, 34,  34,  107, 107, -19,  -19,  -93, -93, 34,  34,  107, 107, -19,  -19,
                                   -49, -49, -40, -40, -86, -86, -78,  -78,  -49, -49, -40, -40, -86, -86, -78,  -78};
  const int32_t input_shape[4] = {1, 4, 4, 1};
  const int32_t output_shape[4] = {1, 8, 8, 1};
  const int out_shape = 1 * 8 * 8 * 1;
  std::vector<int8_t> output(out_shape, 0.0f);
  ASSERT_EQ(ResizeNearestNeighborInt8Simple(input.data(), output.data(), input_shape, output_shape, true, 1, 0, 0,
                                            m0_thread_num),
            NNACL_OK);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 4.resize_nearest_neighbor:input1x4x4x1_output1x8x8x1_half-pixel
TEST_F(HiSparkResizeInt8Test, Resize_Nearest_Neighbor_half_pixel) {
  int m0_thread_num = 1;
  std::vector<int8_t> input = {20, 64, 27, -113, 61, -98, 127, -11, -85, -66, -22, -96, -68, -109, -61, -53};
  std::vector<int8_t> benchmark = {
    20,  20,  64,  64,  27,  27,  -113, -113, 20,  20,  64,  64,  27,  27,  -113, -113, 61,  61,  -98, -98, 127, 127,
    -11, -11, 61,  61,  -98, -98, 127,  127,  -11, -11, -85, -85, -66, -66, -22,  -22,  -96, -96, -85, -85, -66, -66,
    -22, -22, -96, -96, -68, -68, -109, -109, -61, -61, -53, -53, -68, -68, -109, -109, -61, -61, -53, -53};
  const int32_t input_shape[4] = {1, 4, 4, 1};
  const int32_t output_shape[4] = {1, 8, 8, 1};
  const int out_shape = 1 * 8 * 8 * 1;
  std::vector<int8_t> output(out_shape, 0.0f);
  ASSERT_EQ(ResizeNearestNeighborInt8Simple(input.data(), output.data(), input_shape, output_shape, false, 2, 0, 0,
                                            m0_thread_num),
            NNACL_OK);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 5.resize_nearest_neighbor:input2x4x6x9_output2x4x7x7_asymmetric_floor
TEST_F(HiSparkResizeInt8Test, Resize_Nearest_Neighbor_asymmetric_floor) {
  int m0_thread_num = 1;
  std::vector<int8_t> input = {
    -4,  -9,   93,   -109, 75,   67,   -125, -78, -120, 114,  56,   93,   -19,  -27,  10,   37,   -44,  -115, 115,
    24,  81,   72,   100,  3,    26,   -87,  33,  -114, -56,  88,   3,    -115, -43,  -75,  113,  119,  -13,  39,
    -41, -14,  -85,  2,    121,  -39,  26,   112, 57,   -80,  53,   -110, -52,  15,   -32,  -80,  -71,  -60,  117,
    62,  -24,  67,   43,   -39,  60,   2,    -81, 58,   -34,  -72,  -76,  79,   -38,  66,   -122, 84,   64,   18,
    5,   -85,  -67,  101,  93,   57,   97,   86,  4,    -41,  70,   47,   15,   -84,  97,   18,   17,   72,   -14,
    -87, 60,   113,  82,   110,  -97,  -51,  44,  121,  -47,  63,   78,   -79,  55,   -58,  92,   -95,  5,    -45,
    58,  116,  -69,  -14,  108,  54,   33,   -24, -114, -10,  -71,  -48,  -11,  -89,  18,   6,    -42,  -36,  -47,
    -78, 95,   -54,  -40,  69,   -105, 101,  107, 106,  41,   61,   -22,  -119, 120,  90,   113,  -91,  18,   -89,
    -19, -20,  25,   119,  -118, -124, 72,   0,   -85,  -95,  101,  41,   35,   36,   106,  79,   124,  101,  -43,
    72,  88,   62,   -12,  80,   -46,  60,   -77, -17,  12,   119,  -99,  34,   55,   62,   -111, -4,   33,   4,
    1,   74,   105,  -31,  -70,  -100, 85,   88,  -13,  121,  -21,  -126, -42,  21,   -116, -19,  97,   110,  -109,
    -12, -4,   10,   53,   -95,  -108, -19,  111, -75,  107,  -75,  2,    -112, -106, -79,  45,   125,  16,   -74,
    16,  123,  110,  -113, 44,   20,   119,  124, -25,  89,   15,   -98,  47,   34,   -58,  18,   110,  -54,  -46,
    53,  6,    -24,  -59,  -89,  -87,  -35,  -71, 37,   -28,  -30,  -40,  46,   49,   -76,  13,   0,    124,  38,
    -82, -86,  -13,  -104, 106,  102,  -18,  -53, -115, -109, -38,  -85,  -85,  -122, -21,  100,  97,   -40,  -36,
    64,  -90,  99,   68,   109,  -91,  118,  87,  -32,  -119, 78,   97,   -75,  76,   -43,  96,   -122, 39,   -97,
    30,  -59,  54,   -58,  -47,  105,  0,    -38, -15,  123,  -51,  89,   95,   -3,   -59,  12,   93,   52,   -110,
    57,  37,   -51,  99,   30,   -4,   -70,  58,  -31,  22,   -124, -111, -114, -117, 102,  -48,  -65,  113,  11,
    -40, 3,    -29,  14,   51,   4,    -54,  43,  2,    -33,  -11,  -39,  -36,  8,    19,   -50,  2,    -14,  124,
    -45, 75,   123,  -83,  -119, 6,    -93,  127, 43,   73,   89,   119,  -39,  40,   -77,  95,   -35,  27,   67,
    -71, 70,   -44,  -40,  87,   29,   -124, 13,  -75,  80,   92,   -110, -7,   115,  -81,  -66,  -49,  12,   -12,
    -4,  -22,  -125, 108,  56,   0,    64,   99,  -44,  -45,  89,   119,  8,    -49,  -24,  99,   -62,  -72,  7,
    34,  -125, -12,  -114, -97,  -49,  105,  75,  71,   97,   -116, 3,    89,   -59};
  std::vector<int8_t> benchmark = {
    -4,   -9,   93,   -109, 75,   67,   -125, -78, -120, 114,  56,  93,   -19,  -27,  10,   37,   81,   72,   100,
    3,    26,   -87,  33,   -114, -56,  88,   3,   -115, -4,   -9,  93,   -109, 75,   67,   -125, -78,  -120, 114,
    56,   93,   -19,  -27,  10,   37,   81,   72,  100,  3,    26,  -87,  33,   -114, -56,  88,   3,    -115, -13,
    39,   -41,  -14,  -85,  2,    121,  -39,  26,  112,  57,   -80, 53,   -110, -52,  15,   117,  62,   -24,  67,
    43,   -39,  60,   2,    -81,  58,   -34,  -72, -122, 84,   64,  18,   5,    -85,  -67,  101,  93,   57,   97,
    86,   4,    -41,  70,   47,   17,   72,   -14, -87,  60,   113, 82,   110,  -97,  -51,  44,   121,  55,   -58,
    92,   -95,  5,    -45,  58,   116,  -69,  -14, 108,  54,   33,  -24,  -114, -10,  18,   6,    -42,  -36,  -47,
    -78,  95,   -54,  -40,  69,   -105, 101,  -22, -119, 120,  90,  113,  -91,  18,   -89,  -19,  -20,  25,   119,
    -118, -124, 72,   0,    35,   36,   106,  79,  124,  101,  -43, 72,   88,   62,   -12,  80,   12,   119,  -99,
    34,   55,   62,   -111, -4,   33,   4,    1,   74,   105,  -31, -70,  -100, -21,  -126, -42,  21,   -116, -19,
    97,   110,  -109, -12,  -4,   10,   111,  -75, 107,  -75,  2,   -112, -106, -79,  45,   125,  16,   -74,  16,
    123,  110,  -113, -25,  89,   15,   -98,  47,  34,   -58,  18,  110,  -54,  -46,  53,   111,  -75,  107,  -75,
    2,    -112, -106, -79,  45,   125,  16,   -74, 16,   123,  110, -113, -25,  89,   15,   -98,  47,   34,   -58,
    18,   110,  -54,  -46,  53,   -87,  -35,  -71, 37,   -28,  -30, -40,  46,   49,   -76,  13,   0,    124,  38,
    -82,  -86,  -18,  -53,  -115, -109, -38,  -85, -85,  -122, -21, 100,  97,   -40,  68,   109,  -91,  118,  87,
    -32,  -119, 78,   97,   -75,  76,   -43,  96,  -122, 39,   -97, -47,  105,  0,    -38,  -15,  123,  -51,  89,
    95,   -3,   -59,  12,   37,   -51,  99,   30,  -4,   -70,  58,  -31,  22,   -124, -111, -114, -117, 102,  -48,
    -65,  -29,  14,   51,   4,    -54,  43,   2,   -33,  -11,  -39, -36,  8,    124,  -45,  75,   123,  -83,  -119,
    6,    -93,  127,  43,   73,   89,   119,  -39, 40,   -77,  -71, 70,   -44,  -40,  87,   29,   -124, 13,   -75,
    80,   92,   -110, -49,  12,   -12,  -4,   -22, -125, 108,  56,  0,    64,   99,   -44,  -45,  89,   119,  8,
    -72,  7,    34,   -125, -12,  -114, -97,  -49, 105,  75,   71,  97};
  const int32_t input_shape[4] = {2, 6, 9, 4};
  const int32_t output_shape[4] = {2, 7, 7, 4};
  const int out_shape = 2 * 4 * 7 * 7;
  std::vector<int8_t> output(out_shape, 0.0f);
  ASSERT_EQ(ResizeNearestNeighborInt8Simple(input.data(), output.data(), input_shape, output_shape, false, 0, 3, 0,
                                            m0_thread_num),
            NNACL_OK);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 6.ResizeBilinearInt8:input2x5x4x2_output2x6x8x2_align-corners
TEST_F(HiSparkResizeInt8Test, ResizeBilinearInt8) {
  std::vector<int8_t> input = {-53,  124, -122, 116,  65,   79,   18,  63,  -89,  83, 33,  117, -102, -6,  -100, 31,
                               -121, 66,  50,   -40,  45,   -16,  -20, 19,  14,   63, 95,  103, -128, 45,  127,  -65,
                               -39,  -26, -83,  -115, -105, -116, -52, -72, -110, 66, 110, 114, -108, 84,  103,  -125,
                               -47,  106, 72,   74,   -74,  -78,  62,  -41, -124, 53, 30,  69,  125,  -86, -38,  17,
                               118,  -54, 122,  -115, -79,  -99,  115, -27, 46,   71, -18, -11, -81,  122, -102, -47};
  std::vector<int8_t> benchmark = {
    -121, 116,  -121, 116,  -121, 116,  -121, 116, -121, 116,  -121, 116,  -121, 116,  -121, 116,  -121, 116,
    -121, 116,  -121, 116,  -121, 116,  -121, 116, -121, 116,  -121, 116,  -121, 116,  16,   18,   16,   18,
    16,   18,   16,   18,   16,   18,   16,   18,  16,   18,   16,   18,   -39,  -69,  -39,  -69,  -39,  -69,
    -39,  -69,  -39,  -69,  -39,  -69,  -39,  -69, -39,  -69,  117,  -11,  117,  -11,  117,  -11,  117,  -11,
    117,  -11,  117,  -11,  117,  -11,  117,  -11, -82,  -114, -82,  -114, -82,  -114, -82,  -114, -82,  -114,
    -82,  -114, -82,  -114, -82,  -114, 110,  114, 110,  114,  110,  114,  110,  114,  110,  114,  110,  114,
    110,  114,  110,  114,  110,  114,  110,  114, 110,  114,  110,  114,  110,  114,  110,  114,  110,  114,
    110,  114,  114,  79,   114,  79,   114,  79,  114,  79,   114,  79,   114,  79,   114,  79,   114,  79,
    103,  -75,  103,  -75,  103,  -75,  103,  -75, 103,  -75,  103,  -75,  103,  -75,  103,  -75,  30,   86,
    30,   86,   30,   86,   30,   86,   30,   86,  30,   86,   30,   86,   30,   86,   -17,  -10,  -17,  -10,
    -17,  -10,  -17,  -10,  -17,  -10,  -17,  -10, -17,  -10,  -17,  -10};
  const int out_shape = 2 * 6 * 8 * 2;
  std::vector<int8_t> output(out_shape, 0.0f);
  int32_t x_axis_index[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  int32_t x_axis_lower[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  int32_t x_axis_upper[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  int32_t y_axis_index[6] = {1, 1, 1, 1, 1, 1};
  int32_t y_axis_lower[6] = {0, 0, 1, 2, 3, 4};
  int32_t y_axis_upper[6] = {1, 1, 2, 3, 4, 4};
  const ResizeQuantArg resize_float_quant = {
    1, 1, x_axis_index, x_axis_lower, x_axis_upper, y_axis_index, y_axis_lower, y_axis_upper};
  ResizeBilinearInt8(input.data(), output.data(), 2, 5, 4, 6, 8, 2, 0, 48, resize_float_quant);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 7.ResizeNearestNeighborInt8
TEST_F(HiSparkResizeInt8Test, ResizeNearestNeighborInt8) {
  int m0_thread_num = 1;
  std::vector<int8_t> input = {-46, 5, 127, 127, -78, 91, -33, -122, -93, 34, 107, -19, -49, -40, -86, -78};
  std::vector<int8_t> benchmark = {-1, -1, 0,  0,  4,  4,  4,  4,  -1, -1, 0,  0,  4,  4,  4,  4,
                                   -2, -2, 3,  3,  -1, -1, -4, -4, -2, -2, 3,  3,  -1, -1, -4, -4,
                                   -3, -3, 1,  1,  3,  3,  -1, -1, -3, -3, 1,  1,  3,  3,  -1, -1,
                                   -1, -1, -1, -1, -3, -3, -2, -2, -1, -1, -1, -1, -3, -3, -2, -2};
  const int32_t input_shape[4] = {1, 4, 4, 1};
  const int32_t output_shape[4] = {1, 8, 8, 1};
  const int out_shape = 1 * 8 * 8 * 1;
  std::vector<int8_t> output(out_shape, 0);
  const QuantArg quant_in = {0.01, 0};
  const QuantArg quant_out = {0.01, 0};
  int32_t multiplier = 1000000;
  int left_shift = 1;
  int right_shift = 5;
  const QuantMulArg multi = {multiplier, left_shift, right_shift};
  ResizeNearestNeighborInt8(input.data(), output.data(), input_shape, output_shape, false, &multi, &quant_in,
                            &quant_out, 0, 3, 0, m0_thread_num);

  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);

  ASSERT_GT(sim, 0.999999);
}

// 8.ComputeNearestNeighborInt_TFLITE
TEST_F(HiSparkResizeInt8Test, ComputeNearestNeighborInt_tf_align_corners) {
  const int32_t pos = 1;
  const int in_size = 4;
  const int32_t new_size = 4;
  const bool align_corners = true;
  std::vector<int32_t> nearest = {0};
  std::vector<int32_t> benchmark = {1};
  int coordinate_transform_mode = 1;
  int nearest_method = 0;
  ComputeNearestNeighborInt(pos, in_size, new_size, align_corners, nearest.data(), coordinate_transform_mode,
                            nearest_method);

  ASSERT_EQ(nearest, benchmark);
  float sim = get_cosine_similarity(nearest.data(), benchmark.data(), benchmark.size());

  ASSERT_GT(sim, 0.999999);
}

// 8.ComputeNearestNeighborInt_TFLITE
TEST_F(HiSparkResizeInt8Test, ComputeNearestNeighborInt_tf_hafl_pixel) {
  const int32_t pos = 1;
  const int in_size = 4;
  const int32_t new_size = 4;
  const bool align_corners = false;
  std::vector<int32_t> nearest = {0};
  std::vector<int32_t> benchmark = {1};
  int coordinate_transform_mode = 2;
  int nearest_method = 0;
  ComputeNearestNeighborInt(pos, in_size, new_size, align_corners, nearest.data(), coordinate_transform_mode,
                            nearest_method);

  ASSERT_EQ(nearest, benchmark);
  float sim = get_cosine_similarity(nearest.data(), benchmark.data(), benchmark.size());

  ASSERT_GT(sim, 0.999999);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
