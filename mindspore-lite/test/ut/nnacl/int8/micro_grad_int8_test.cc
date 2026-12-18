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
#include "nnacl_c/int8_grad/concat_grad_int8.h"
#include "nnacl_c/int8_grad/div_grad_int8.h"

namespace mindspore::lite {
TEST(MicroGradInt8Test, ConcatUsesFullOutputStride) {
  const float dy[] = {1, 2, 3, 4, 5, 6};
  float dx[2] = {};
  for (size_t offset = 0; offset < 3; ++offset) {
    ConcatGradInt8Slice(dy, dx, 2, 1, 1, offset, 3, 0.5f);
    EXPECT_FLOAT_EQ(dx[0], dy[offset] * 0.5f);
    EXPECT_FLOAT_EQ(dx[1], dy[3 + offset] * 0.5f);
  }
}

TEST(MicroGradInt8Test, DivAccumulatesBroadcastDerivatives) {
  const int32_t shape[] = {2, 2};
  const int32_t scalar[] = {1, 1};
  const int8_t x[] = {2, 3, 4, 5};
  int8_t denominator = 3;
  const float dy[] = {1, 1, 1, 1};
  float dx[4] = {};
  float db = 0;
  ASSERT_EQ(DivGradInt8(dy, x, &denominator, dx, &db, shape, scalar, shape, 2, 1, 1, 1, 1, 1), 0);
  for (auto value : dx) {
    EXPECT_FLOAT_EQ(value, 0.5f);
  }
  EXPECT_FLOAT_EQ(db, -2.5f);
  denominator = 1;
  EXPECT_NE(DivGradInt8(dy, x, &denominator, dx, &db, shape, scalar, shape, 2, 1, 1, 1, 1, 1), 0);
}
}  // namespace mindspore::lite
