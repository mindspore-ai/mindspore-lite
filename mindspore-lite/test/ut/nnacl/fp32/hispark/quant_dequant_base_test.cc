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
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkQuantDequantBaseTest : public ::testing::Test {
 public:
  HiSparkQuantDequantBaseTest() {}
};

TEST_F(HiSparkQuantDequantBaseTest, QuantizeFp32ToInt8) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int8_t> benchmark = {119, 127, 127, 127, 36, 36,  -1,  127, 127, 127, -15, 127,
                                   127, 57,  46,  47,  92, 127, 127, 87,  127, 30,  88,  116};
  std::vector<int8_t> output(benchmark.size());
  DoQuantizeFp32ToInt8(input.data(), output.data(), 0.026384, -23, 24, -128, 127);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkQuantDequantBaseTest, DequantizeInt8ToFp32) {
  std::vector<int8_t> input = {119, 127, 127, 127, 36, 36,  -1,  127, 127, 127, -15, 127,
                               127, 57,  46,  47,  92, 127, 127, 87,  127, 30,  88,  116};
  std::vector<float> benchmark = {3.74653, 3.9576, 3.9576,   3.9576,  1.55666, 1.55666, 0.580448, 3.9576,
                                  3.9576,  3.9576, 0.211072, 3.9576,  3.9576,  2.11072, 1.8205,   1.84688,
                                  3.03416, 3.9576, 3.9576,   2.90224, 3.9576,  1.39835, 2.92862,  3.66738};
  std::vector<float> output(benchmark.size());
  DoDequantizeInt8ToFp32(input.data(), output.data(), 0.026384, -23, 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-4);
  }
}

TEST_F(HiSparkQuantDequantBaseTest, QuantizeFp32ToUInt8) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<uint8_t> benchmark = {159, 255, 255, 244, 76,  76,  39,  255, 245, 255, 25,  255,
                                    255, 97,  86,  87,  132, 216, 181, 127, 249, 70,  128, 156};
  std::vector<uint8_t> output(benchmark.size());
  DoQuantizeFp32ToUInt8(input.data(), output.data(), 0.026384, 17, 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkQuantDequantBaseTest, DequantizeUInt8ToFp32) {
  std::vector<uint8_t> input = {159, 255, 255, 244, 76,  76,  39,  255, 245, 255, 25,  255,
                                255, 97,  86,  87,  132, 216, 181, 127, 249, 70,  128, 156};
  std::vector<float> benchmark = {3.74653, 6.27939, 6.27939,  5.98917, 1.55666, 1.55666, 0.580448, 6.27939,
                                  6.01555, 6.27939, 0.211072, 6.27939, 6.27939, 2.11072, 1.8205,   1.84688,
                                  3.03416, 5.25042, 4.32698,  2.90224, 6.12109, 1.39835, 2.92862,  3.66738};
  std::vector<float> output(benchmark.size());
  DoDequantizeUInt8ToFp32(input.data(), output.data(), 0.026384, 17, 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-4);
  }
}

TEST_F(HiSparkQuantDequantBaseTest, Int8ToUInt8) {
  std::vector<int8_t> input = {119, 127, 127, 127, 36, 36,  -1,  127, 127, 127, -15, 127,
                               127, 57,  46,  47,  92, 127, 127, 87,  127, 30,  88,  116};
  std::vector<uint8_t> benchmark = {247, 255, 255, 255, 164, 164, 127, 255, 255, 255, 113, 255,
                                    255, 185, 174, 175, 220, 255, 255, 215, 255, 158, 216, 244};
  std::vector<uint8_t> output(benchmark.size());
  Int8ToUInt8(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkQuantDequantBaseTest, UInt8ToInt8) {
  std::vector<uint8_t> input = {159, 255, 255, 244, 76,  76,  39,  255, 245, 255, 25,  255,
                                255, 97,  86,  87,  132, 216, 181, 127, 249, 70,  128, 156};
  std::vector<int8_t> benchmark = {31,  127, 127, 116, -52, -52, -89, 127, 117, 127, -103, 127,
                                   127, -31, -42, -41, 4,   88,  53,  -1,  121, -58, 0,    28};
  std::vector<int8_t> output(benchmark.size());
  UInt8ToInt8(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-4);
  }
}

TEST_F(HiSparkQuantDequantBaseTest, QuantizeFp32ToInt8FromUint8Source) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int8_t> benchmark = {119, 127, 127, 127, 36, 36,  -1,  127, 127, 127, -15, 127,
                                   127, 57,  46,  47,  92, 127, 127, 87,  127, 30,  88,  116};
  std::vector<int8_t> output(benchmark.size());
  DoQuantizeFp32ToInt8FromUint8Source(input.data(), output.data(), 0.026384, -23, 24, -128, 127);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
