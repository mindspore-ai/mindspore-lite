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
#include "nnacl_c/kernel/reverse.h"

extern "C" int ReverseRun(void *cdata, int task_id, float l, float r);

namespace mindspore::lite {
TEST(ReverseFp32Test, PartialFinalTaskDoesNotWritePastEnd) {
  float data[] = {1, 2, 3, 4, 5, 99};
  float output[6] = {};
  int indices[] = {4, 3, 2, 1, 0, 5};
  TensorC input_tensor{};
  TensorC output_tensor{};
  input_tensor.data_ = data;
  output_tensor.data_ = output;
  TensorC *inputs[] = {&input_tensor};
  TensorC *outputs[] = {&output_tensor};
  ReverseStruct kernel{};
  kernel.base_.in_ = inputs;
  kernel.base_.out_ = outputs;
  kernel.thread_stride_ = 2;
  kernel.data_size_ = 5;
  kernel.tmp_ = indices;
  for (int task = 0; task < 3; ++task) {
    ASSERT_EQ(ReverseRun(&kernel, task, 0, 0), NNACL_OK);
  }
  for (int i = 0; i < kernel.data_size_; ++i) {
    EXPECT_EQ(output[i], data[4 - i]);
  }
  EXPECT_EQ(output[5], 0);
}
}  // namespace mindspore::lite
