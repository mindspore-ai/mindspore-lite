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
#include <algorithm>
#include <numeric>
#include <vector>
#include <cmath>
#include "nnacl_c/int8/softmax_int8.h"

#include "nnacl_c/errorcode.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSoftmaxInt8Test : public ::testing::Test {
 public:
  HiSparkSoftmaxInt8Test() {}
};

// Scale 0.1 in Q5.26 has multiplier 0.8 * 2^31 and left shift 23.
// The kernel stores the negative of the output zero point.
void CheckSoftmaxRow(const std::vector<int8_t> &input, int zero_point) {
  const int size = static_cast<int>(input.size());
  const int shape[] = {1, size};
  SoftmaxQuantArg quant = {{0.1f, -8}, {1.0f / 256, -zero_point}, -128, 127, 1717986918, 23, 0};
  std::vector<int32_t> exp_data(size);
  int32_t sum = 0;
  std::vector<int8_t> output(size);
  ASSERT_EQ(SoftmaxInt8(input.data(), output.data(), 1, exp_data.data(), &sum, shape, 2, 1, &quant), NNACL_OK);
  const double total =
    std::accumulate(input.begin(), input.end(), 0.0, [](double sum, int8_t x) { return sum + std::exp(x * 0.1); });
  for (int i = 0; i < size; ++i) {
    const double probability = std::exp(input[i] * 0.1) / total;
    const int expected = std::min(127, static_cast<int>(std::round(probability * 256)) + zero_point);
    ASSERT_EQ(output[i], expected);
  }
}

void CheckInvalidScale(float scale) {
  const int shape[] = {1, 4};
  const int8_t input[] = {-1, 1, 1, -1};
  SoftmaxQuantArg quant = {{0.1f, -8}, {scale, 0}, -128, 127, 1717986918, 23, 0};
  int32_t exp_data[4] = {};
  int32_t sum = 0;
  int8_t output[4] = {};
  ASSERT_EQ(SoftmaxInt8(input, output, 1, exp_data, &sum, shape, 2, 1, &quant), NNACL_PARAM_INVALID);
}

TEST_F(HiSparkSoftmaxInt8Test, InputScalar) { CheckSoftmaxRow({5}, 0); }
TEST_F(HiSparkSoftmaxInt8Test, InputVector) { CheckSoftmaxRow({63, 52, 52, 63}, 0); }
TEST_F(HiSparkSoftmaxInt8Test, Scale0) { CheckInvalidScale(0.0f); }
TEST_F(HiSparkSoftmaxInt8Test, ScaleMinus1) { CheckInvalidScale(-0.1f); }
TEST_F(HiSparkSoftmaxInt8Test, InputInt8Min) { CheckSoftmaxRow({-128, -128, -128, -128}, -128); }
TEST_F(HiSparkSoftmaxInt8Test, InputInt8Max) { CheckSoftmaxRow({127, 127, 127, 127}, -128); }
TEST_F(HiSparkSoftmaxInt8Test, Zp0) { CheckSoftmaxRow({0, 0, 0, 0}, 0); }
TEST_F(HiSparkSoftmaxInt8Test, Zp127) { CheckSoftmaxRow({0, 0, 0, 0}, 127); }

TEST_F(HiSparkSoftmaxInt8Test, axisf3Int8) {
  const int32_t shape[] = {2, 10, 5};
  SoftmaxQuantArg quant = {{0.01947384f, 18}, {0.003704824f, 128}, -128, 127, 1338232064, 21, 0};
  const std::vector<int8_t> input = {
    1,   -76, 65,   7,   26,  -60, -11,  -3,  -43, -92, 17,  39,  -34, -103, -31, -6, 6,   -14,  -25, -17,
    46,  -3,  -111, -57, -2,  -80, 11,   -55, -74, 17,  58,  7,   50,  -27,  23,  28, 4,   -92,  -5,  25,
    -14, -18, -25,  -33, -77, -80, -104, -34, 127, -22, 10,  -19, -26, -2,   34,  21, 34,  -34,  -2,  -7,
    95,  -21, -79,  -7,  -38, 5,   2,    -83, 121, -16, -50, -56, -16, -60,  23,  -9, -47, -128, -59, -55,
    -24, 106, -42,  -57, -66, 119, -57,  -75, -65, -39, -25, -82, -64, -19,  -87, -5, -33, -85,  30,  12};
  std::vector<int8_t> output(input.size());
  std::vector<int32_t> exp_data(input.size()), sum(50);
  ASSERT_EQ(SoftmaxInt8(input.data(), output.data(), 1, exp_data.data(), sum.data(), shape, 3, 0, &quant), NNACL_OK);
  for (int i = 0; i < 100; ++i) {
    const int other = (i + 50) % 100;
    const double probability = 1.0 / (1.0 + std::exp((input[other] - input[i]) * 0.01947384));
    const int expected = std::min(127, static_cast<int>(std::round(probability / 0.003704824)) - 128);
    ASSERT_LE(std::abs(output[i] - expected), 1) << "index " << i;
  }
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
