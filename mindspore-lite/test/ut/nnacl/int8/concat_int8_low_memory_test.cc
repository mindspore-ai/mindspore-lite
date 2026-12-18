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
#include "nnacl_c/int8/concat_int8.h"

namespace mindspore::lite {
TEST(ConcatInt8LowMemoryTest, UnequalWidthsAndDistinctQuantization) {
  const int8_t left[] = {-1, 1, 3, 5, 7, 9};
  const int8_t right[] = {-128, -127};
  const int8_t *inputs[] = {left, right};
  const int32_t widths[] = {3, 1};
  const float multipliers[] = {0.5f, 1.5f};
  const int32_t zero_points[] = {3, -128};
  int8_t output[8] = {};
  Int8ConcatLowMemory(inputs, output, 2, 2, widths, 1, multipliers, zero_points, -2);
  const int8_t expected[] = {-4, -3, -2, -2, -1, 0, 1, 0};
  for (size_t i = 0; i < sizeof(output); ++i) {
    EXPECT_EQ(output[i], expected[i]) << i;
  }
}

TEST(ConcatInt8LowMemoryTest, PreservesInnerBlocksAndSaturates) {
  const int8_t left[] = {-100, 100};
  const int8_t right[] = {2, 3, 4, 5};
  const int8_t *inputs[] = {left, right};
  const int32_t widths[] = {1, 2};
  const float multipliers[] = {2.0f, 1.0f};
  const int32_t zero_points[] = {0, 0};
  int8_t output[6] = {};
  Int8ConcatLowMemory(inputs, output, 1, 2, widths, 2, multipliers, zero_points, 0);
  const int8_t expected[] = {-128, 127, 2, 3, 4, 5};
  for (size_t i = 0; i < sizeof(output); ++i) {
    EXPECT_EQ(output[i], expected[i]) << i;
  }
}
}  // namespace mindspore::lite
