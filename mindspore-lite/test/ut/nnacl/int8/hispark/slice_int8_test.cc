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
#include "nnacl_c/int8/slice_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/errorcode.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSliceInt8Test : public ::testing::Test {
 public:
  HiSparkSliceInt8Test() {}
};

TEST_F(HiSparkSliceInt8Test, Testcase01) {
  std::vector<float> input_x = {0.000000,  1.000000,  2.000000,  3.000000,  4.000000,  5.000000,  6.000000,  7.000000,
                                8.000000,  9.000000,  10.000000, 11.000000, 12.000000, 13.000000, 14.000000, 15.000000,
                                16.000000, 17.000000, 18.000000, 19.000000, 20.000000, 21.000000, 22.000000, 23.000000,
                                24.000000, 25.000000, 26.000000, 27.000000, 28.000000, 29.000000, 30.000000, 31.000000,
                                32.000000, 33.000000, 34.000000, 35.000000, 36.000000, 37.000000, 38.000000, 39.000000};
  std::vector<float> benchmark = {
    7.000000,  8.000000,  9.000000,  12.000000, 13.000000, 14.000000,
    27.000000, 28.000000, 29.000000, 32.000000, 33.000000, 34.000000,
  };
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input_x.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input_x.data(), quant_input.data(), 0.1529411822557449341, -128, 40, -128, 127); }
  {
    const SliceStruct slice_struct = {
      {}, 0, {0, 0, 0, 0, 0, 0, 1, 2}, {1, 1, 1, 1, 1, 2, 2, 3}, {1, 1, 1, 1, 1, 2, 4, 5}, {1, 1, 1, 1, 1, 2, 3, 5}, 8};
    const SliceQuantArg quant_arg = {{0.152941, -128}, {0.133333, -128}, -128, 127, {1231645056, 1, 0}};
    SliceInt8(quant_input.data(), quant_output.data(), &slice_struct, &quant_arg, 0, 1);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.1333333402872085571, -128, 12); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

TEST_F(HiSparkSliceInt8Test, Testcase02) {
  std::vector<float> input_x = {0.000000,  1.000000,  2.000000,  3.000000,  4.000000,  5.000000,  6.000000,  7.000000,
                                8.000000,  9.000000,  10.000000, 11.000000, 12.000000, 13.000000, 14.000000, 15.000000,
                                16.000000, 17.000000, 18.000000, 19.000000, 20.000000, 21.000000, 22.000000, 23.000000,
                                24.000000, 25.000000, 26.000000, 27.000000, 28.000000, 29.000000, 30.000000, 31.000000,
                                32.000000, 33.000000, 34.000000, 35.000000, 36.000000, 37.000000, 38.000000, 39.000000};
  std::vector<float> benchmark = {7.000000};
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input_x.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input_x.data(), quant_input.data(), 0.1529411822557449341, -128, 40, -128, 127); }
  {
    const SliceStruct slice_struct = {
      {}, 0, {0, 0, 0, 0, 0, 0, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 2, 4, 5}, {1, 1, 1, 1, 1, 1, 2, 3}, 8};
    const SliceQuantArg quant_arg = {{0.152941, -128}, {0.027451, -128}, -128, 127, {1495569024, 3, 0}};
    SliceInt8(quant_input.data(), quant_output.data(), &slice_struct, &quant_arg, 0, 1);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.02745098061859607697, -128, 1); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

TEST_F(HiSparkSliceInt8Test, Testcase03) {
  std::vector<float> input_x = {0.000000,  1.000000,  2.000000,  3.000000,  4.000000,  5.000000,  6.000000,  7.000000,
                                8.000000,  9.000000,  10.000000, 11.000000, 12.000000, 13.000000, 14.000000, 15.000000,
                                16.000000, 17.000000, 18.000000, 19.000000, 20.000000, 21.000000, 22.000000, 23.000000,
                                24.000000, 25.000000, 26.000000, 27.000000, 28.000000, 29.000000, 30.000000, 31.000000,
                                32.000000, 33.000000, 34.000000, 35.000000, 36.000000, 37.000000, 38.000000, 39.000000};
  std::vector<float> benchmark = {7.000000,  8.000000,  9.000000,  12.000000, 13.000000, 14.000000,
                                  17.000000, 18.000000, 19.000000, 27.000000, 28.000000, 29.000000,
                                  32.000000, 33.000000, 34.000000, 37.000000, 38.000000, 39.000000};
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input(input_x.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input_x.data(), quant_input.data(), 0.1529411822557449341, -128, 40, -128, 127); }
  {
    const SliceStruct slice_struct = {
      {}, 0, {0, 0, 0, 0, 0, 0, 1, 2}, {1, 1, 1, 1, 1, 2, 3, 3}, {1, 1, 1, 1, 1, 2, 4, 5}, {1, 1, 1, 1, 1, 2, 4, 5}, 8};
    const SliceQuantArg quant_arg = {{0.152941, -128}, {0.152941, -128}, -128, 127, {1073741824, 1, 0}};
    SliceInt8(quant_input.data(), quant_output.data(), &slice_struct, &quant_arg, 0, 1);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.1529411822557449341, -128, 18); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
