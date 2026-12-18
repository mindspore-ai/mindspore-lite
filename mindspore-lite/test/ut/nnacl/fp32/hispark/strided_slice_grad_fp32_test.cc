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
#include "nnacl_c/fp32_grad/strided_slice_grad_fp32.h"

namespace mindspore::hispark {
TEST(HiSparkStridedSliceGradFp32Test, ReverseEveryOtherElement) {
  const int32_t input_shape[] = {5};
  const int32_t output_shape[] = {3};
  const int32_t begins[] = {4};
  const int32_t strides[] = {-2};
  const float dy[] = {1, 2, 3};
  float dx[] = {9, 9, 9, 9, 9};
  const float expected[] = {3, 0, 2, 0, 1};
  StridedSliceGradFp32(dy, dx, input_shape, output_shape, begins, strides, 1);
  for (int i = 0; i < input_shape[0]; ++i) {
    EXPECT_FLOAT_EQ(dx[i], expected[i]);
  }
}

TEST(HiSparkStridedSliceGradFp32Test, ReverseRowsAndSelectColumns) {
  const int32_t input_shape[] = {2, 3};
  const int32_t output_shape[] = {2, 2};
  const int32_t begins[] = {1, 0};
  const int32_t strides[] = {-1, 2};
  const float dy[] = {1, 2, 3, 4};
  float dx[6] = {};
  const float expected[] = {3, 0, 4, 1, 0, 2};
  StridedSliceGradFp32(dy, dx, input_shape, output_shape, begins, strides, 2);
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(dx[i], expected[i]);
  }
}
}  // namespace mindspore::hispark
