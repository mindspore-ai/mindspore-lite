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
#include "nnacl_c/int8_grad/convolution_grad_int8.h"
#include "nnacl_c/int8_grad/matmul_grad_int8.h"

namespace mindspore::lite {
TEST(FrozenQasGradTest, PreserveInputGradientWithoutWeightUpdates) {
  ConvParameter conv{};
  conv.input_batch_ = 1;
  conv.input_h_ = 1;
  conv.input_w_ = 1;
  conv.input_channel_ = 2;
  conv.output_h_ = 1;
  conv.output_w_ = 1;
  conv.output_channel_ = 1;
  conv.kernel_h_ = 1;
  conv.kernel_w_ = 1;
  const int8_t input[] = {4, -1};
  const int8_t weight[] = {2, -3};
  const int8_t output[] = {6};
  const float scale[] = {0.5f};
  const float dy[] = {4.0f};
  float dx[2] = {};
  Conv2DGradInt8(dy, input, weight, output, &conv, scale, 1, 0, 0, dx, nullptr, nullptr);
  EXPECT_FLOAT_EQ(dx[0], 4.0f);
  EXPECT_FLOAT_EQ(dx[1], -6.0f);

  float dw[2] = {};
  float db = 0.0f;
  Conv2DGradInt8(dy, input, weight, output, &conv, scale, 1, 0, 0, nullptr, dw, &db);
  EXPECT_FLOAT_EQ(dw[0], 6.0f);
  EXPECT_FLOAT_EQ(dw[1], -4.0f);
  EXPECT_FLOAT_EQ(db, 2.0f);

  float matmul_dx[2] = {};
  MatMulGradInt8(input, weight, dy, matmul_dx, nullptr, nullptr, scale, 1, 1, 2, 1, 1);
  EXPECT_FLOAT_EQ(matmul_dx[0], 4.0f);
  EXPECT_FLOAT_EQ(matmul_dx[1], -6.0f);
}
}  // namespace mindspore::lite
