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
#include <cstdlib>
#include <vector>
#include "gtest/gtest.h"
#include "include/errorcode.h"
#include "src/litert/kernel/cpu/int8/lstm_int8.h"

namespace mindspore {
TEST(LstmInt8PrepareTest, RestoresOriginalTensorsAfterFailureAndRetry) {
  lite::Tensor float_input(kNumberTypeFloat32, {1});
  ASSERT_NE(float_input.MutableData(), nullptr);
  *static_cast<float *>(float_input.data()) = 1.0f;
  lite::Tensor int8_input(kNumberTypeInt8, {1});
  lite::Tensor output(kNumberTypeInt8, {1});
  const std::vector<lite::Tensor *> inputs{&float_input, &int8_input};
  const std::vector<lite::Tensor *> outputs{&output};
  auto *parameter = static_cast<LstmParameter *>(std::calloc(1, sizeof(LstmParameter)));
  ASSERT_NE(parameter, nullptr);
  lite::InnerContext context;
  kernel::LstmInt8CPUKernel kernel(&parameter->op_parameter_, inputs, outputs, &context);

  // Missing quantization parameters fail after the FP32 shadow tensors are installed.
  for (int attempt = 0; attempt < 2; ++attempt) {
    EXPECT_EQ(kernel.Prepare(), lite::RET_ERROR);
    ASSERT_EQ(kernel.in_tensors(), inputs);
    ASSERT_EQ(kernel.out_tensors(), outputs);
  }
}
}  // namespace mindspore
