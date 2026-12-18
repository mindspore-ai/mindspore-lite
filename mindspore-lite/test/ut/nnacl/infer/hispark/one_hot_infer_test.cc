/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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
#include <vector>
#include "nnacl_c/infer/one_hot_infer.h"
#include "nnacl_c/one_hot_parameter.h"

namespace mindspore {
namespace hispark {
namespace {

class HiSparkOneHotInferTest : public ::testing::Test {
 public:
  HiSparkOneHotInferTest() {}
};

TEST_F(HiSparkOneHotInferTest, OneHotInferTest0) {
  TensorC indices = {};
  indices.shape_size_ = 2;
  indices.shape_[0] = 5;
  indices.shape_[1] = 4;
  int depth_data = 3;
  TensorC depth = {};
  depth.data_type_ = kNumberTypeInt32;
  depth.data_ = &depth_data;
  TensorC on_value = {};
  on_value.data_type_ = kNumberTypeFloat32;
  TensorC output = {};
  const TensorC *inputs[] = {&indices, &depth, &on_value};
  TensorC *outputs[] = {&output};
  OneHotParameter parameter = {{}, -2};
  int ret = OneHotInferShape(inputs, 3, outputs, 1, &parameter.op_parameter_);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 3u);
  ASSERT_EQ(outputs[0]->shape_[0], 5);
  ASSERT_EQ(outputs[0]->shape_[1], 3);
  ASSERT_EQ(outputs[0]->shape_[2], 4);
  ASSERT_EQ(outputs[0]->data_type_, kNumberTypeFloat32);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
