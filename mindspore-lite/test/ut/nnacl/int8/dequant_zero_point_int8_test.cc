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
#include <array>
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

namespace {
TEST(DequantInt8Test, SymmetricScaleAndTail) {
  std::array<int8_t, 257> input{};
  for (size_t i = 0; i < 256; ++i) {
    input[i] = static_cast<int8_t>(static_cast<int>(i) + INT8_MIN);
  }
  input.back() = 37;
  for (int size : {255, 256, 257}) {
    std::array<float, 258> output{};
    output[size] = 42.0f;
    DoDequantizeInt8ToFp32ZeroPoint0(input.data(), output.data(), 0.125f, size);
    for (int i = 0; i < size; ++i) {
      EXPECT_FLOAT_EQ(output[i], input[i] * 0.125f);
    }
    EXPECT_EQ(output[size], 42.0f);
  }
}
}  // namespace
