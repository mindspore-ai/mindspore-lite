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
#include "nnacl_c/fp32_grad/gather_grad_fp32.h"

namespace mindspore::lite {
TEST(MicroGradFp32Test, GatherAccumulatesRepeatedIndices) {
  const float dy[] = {1, 2, 3, 4};
  const int32_t indices[] = {0, -1, 0, 1};
  float dx[3] = {};
  ASSERT_EQ(GatherGradFp32(dy, indices, dx, 1, 3, 4, 1), 0);
  EXPECT_FLOAT_EQ(dx[0], 4);
  EXPECT_FLOAT_EQ(dx[1], 4);
  EXPECT_FLOAT_EQ(dx[2], 2);
  const int32_t invalid[] = {3};
  EXPECT_NE(GatherGradFp32(dy, invalid, dx, 1, 3, 1, 1), 0);
}
}  // namespace mindspore::lite
