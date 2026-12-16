/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <cstdint>

#include "common/common_test.h"
#include "nnacl_c/infer/strided_slice_infer.h"

namespace mindspore {

class StridedSliceInferTest : public mindspore::CommonTest {
 protected:
  template <size_t N>
  static TensorC IndexTensor(int (&data)[N]) {
    TensorC tensor = {};
    tensor.data_type_ = kNumberTypeInt32;
    tensor.shape_size_ = 1;
    tensor.shape_[0] = N;
    tensor.data_ = data;
    return tensor;
  }
};

TEST_F(StridedSliceInferTest, StridedSliceInferTest0) {
  size_t inputs_size = 1;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 3;
  inputs[0]->shape_[0] = 3;
  inputs[0]->shape_[1] = 3;
  inputs[0]->shape_[2] = 3;
  std::vector<TensorC *> outputs(1, NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_[0] = 1;
  parameter->begins_[1] = 0;
  parameter->begins_[2] = 0;
  parameter->ends_[0] = 2;
  parameter->ends_[1] = 1;
  parameter->ends_[2] = 3;
  parameter->strides_[0] = 1;
  parameter->strides_[1] = 1;
  parameter->strides_[2] = 1;
  parameter->num_axes_ = 3;
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 3);
  ASSERT_EQ(outputs[0]->shape_[0], 1);
  ASSERT_EQ(outputs[0]->shape_[1], 1);
  ASSERT_EQ(outputs[0]->shape_[2], 3);
  delete parameter;
  for (size_t i = 0; i < inputs_size; i++) {
    delete inputs[i];
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
}

TEST_F(StridedSliceInferTest, StridedSliceInferTest1) {
  size_t inputs_size = 1;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 3;
  inputs[0]->shape_[0] = 3;
  inputs[0]->shape_[1] = 3;
  inputs[0]->shape_[2] = 3;
  std::vector<TensorC *> outputs(1, NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_[0] = 1;
  parameter->begins_[1] = 0;
  parameter->begins_[2] = 0;
  parameter->ends_[0] = 2;
  parameter->ends_[1] = 2;
  parameter->ends_[2] = 3;
  parameter->strides_[0] = 1;
  parameter->strides_[1] = 1;
  parameter->strides_[2] = 1;
  parameter->num_axes_ = 3;
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 3);
  ASSERT_EQ(outputs[0]->shape_[0], 1);
  ASSERT_EQ(outputs[0]->shape_[1], 2);
  ASSERT_EQ(outputs[0]->shape_[2], 3);
  delete parameter;
  for (size_t i = 0; i < inputs_size; i++) {
    delete inputs[i];
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
}

TEST_F(StridedSliceInferTest, StridedSliceInferTest2) {
  size_t inputs_size = 1;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 3;
  inputs[0]->shape_[0] = 3;
  inputs[0]->shape_[1] = 3;
  inputs[0]->shape_[2] = 3;
  std::vector<TensorC *> outputs(1, NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_[0] = 1;
  parameter->begins_[1] = -1;
  parameter->begins_[2] = 0;
  parameter->ends_[0] = 2;
  parameter->ends_[1] = -3;
  parameter->ends_[2] = 3;
  parameter->strides_[0] = 1;
  parameter->strides_[1] = -1;
  parameter->strides_[2] = 1;
  parameter->num_axes_ = 3;
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 3);
  ASSERT_EQ(outputs[0]->shape_[0], 1);
  ASSERT_EQ(outputs[0]->shape_[1], 2);
  ASSERT_EQ(outputs[0]->shape_[2], 3);
  delete parameter;
  for (size_t i = 0; i < inputs_size; i++) {
    delete inputs[i];
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
}

TEST_F(StridedSliceInferTest, StridedSliceInferTest3) {
  size_t inputs_size = 1;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 1;
  inputs[0]->shape_[0] = 5;
  std::vector<TensorC *> outputs(1, NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_[0] = 0;
  parameter->ends_[0] = 3;
  parameter->strides_[0] = 1;
  parameter->num_axes_ = 1;
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 1);
  ASSERT_EQ(outputs[0]->shape_[0], 3);
  delete parameter;
  for (size_t i = 0; i < inputs_size; i++) {
    delete inputs[i];
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
}

TEST_F(StridedSliceInferTest, StridedSliceInferTest4) {
  size_t inputs_size = 1;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 1;
  inputs[0]->shape_[0] = 5;
  std::vector<TensorC *> outputs(1, NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_[0] = 1;
  parameter->ends_[0] = -2;
  parameter->strides_[0] = 1;
  parameter->num_axes_ = 1;
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 1);
  ASSERT_EQ(outputs[0]->shape_[0], 2);

  delete parameter;
  for (size_t i = 0; i < inputs_size; i++) {
    delete inputs[i];
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
}

TEST_F(StridedSliceInferTest, StridedSliceInferTest5) {
  size_t inputs_size = 4;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 1;
  inputs[0]->shape_[0] = 5;
  int *begin_vector = reinterpret_cast<int *>(malloc(sizeof(int)));
  begin_vector[0] = 1;
  int *end_vector = reinterpret_cast<int *>(malloc(sizeof(int)));
  end_vector[0] = -2;
  int *stride_vector = reinterpret_cast<int *>(malloc(sizeof(int)));
  stride_vector[0] = 1;
  // GetInt32DataFromTensor requires int32 begin/end/stride tensors
  inputs[1] = new TensorC();
  inputs[1]->data_ = begin_vector;
  inputs[1]->shape_size_ = 1;
  inputs[1]->shape_[0] = 1;
  inputs[1]->data_type_ = kNumberTypeInt32;
  inputs[2] = new TensorC();
  inputs[2]->data_ = end_vector;
  inputs[2]->shape_size_ = 1;
  inputs[2]->shape_[0] = 1;
  inputs[2]->data_type_ = kNumberTypeInt32;
  inputs[3] = new TensorC();
  inputs[3]->data_ = stride_vector;
  inputs[3]->shape_size_ = 1;
  inputs[3]->shape_[0] = 1;
  inputs[3]->data_type_ = kNumberTypeInt32;
  std::vector<TensorC *> outputs;
  outputs.push_back(NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 1);
  ASSERT_EQ(outputs[0]->shape_[0], 2);
  delete parameter;
  delete inputs[0];
  delete inputs[1];
  delete inputs[2];
  delete inputs[3];
  delete outputs[0];
  free(begin_vector);
  free(end_vector);
  free(stride_vector);
}

TEST_F(StridedSliceInferTest, StridedSliceInferTest6) {
  size_t inputs_size = 4;
  std::vector<TensorC *> inputs(inputs_size, NULL);
  inputs[0] = new TensorC();
  inputs[0]->shape_size_ = 3;
  inputs[0]->shape_[0] = 3;
  inputs[0]->shape_[1] = 3;
  inputs[0]->shape_[2] = 3;
  std::vector<int> begin_vector = {1, 0, 0};
  std::vector<int> end_vector = {2, 1, 3};
  std::vector<int> stride_vector = {1, 1, 1};
  // GetInt32DataFromTensor requires int32 begin/end/stride tensors
  inputs[1] = new TensorC();
  inputs[1]->data_ = begin_vector.data();
  inputs[1]->shape_size_ = 1;
  inputs[1]->shape_[0] = 3;
  inputs[1]->data_type_ = kNumberTypeInt32;
  inputs[2] = new TensorC();
  inputs[2]->data_ = end_vector.data();
  inputs[2]->shape_size_ = 1;
  inputs[2]->shape_[0] = 3;
  inputs[2]->data_type_ = kNumberTypeInt32;
  inputs[3] = new TensorC();
  inputs[3]->data_ = stride_vector.data();
  inputs[3]->shape_size_ = 1;
  inputs[3]->shape_[0] = 3;
  inputs[3]->data_type_ = kNumberTypeInt32;
  std::vector<TensorC *> outputs(1, NULL);
  outputs[0] = new TensorC();
  StridedSliceParameter *parameter = new StridedSliceParameter();
  parameter->begins_mask_ = 0;
  parameter->ends_mask_ = 0;
  parameter->ellipsisMask_ = 0;
  parameter->newAxisMask_ = 0;
  parameter->shrinkAxisMask_ = 0;
  int ret = StridedSliceInferShape((const TensorC **)inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                                   reinterpret_cast<OpParameter *>(parameter));
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(outputs[0]->shape_size_, 3);
  ASSERT_EQ(outputs[0]->shape_[0], 1);
  ASSERT_EQ(outputs[0]->shape_[1], 1);
  ASSERT_EQ(outputs[0]->shape_[2], 3);
  delete parameter;
}

TEST_F(StridedSliceInferTest, StridedSliceInferTestINT32MaxEnd) {
  constexpr int kRank = 4;
  constexpr int kAxis0Mask = 1;
  TensorC input = {};
  input.shape_size_ = kRank;
  SetShape(input.shape_, {1, 640, 640, 3}, input.shape_size_);
  input.data_type_ = kNumberTypeFloat32;
  input.format_ = Format_NHWC;

  int begins[] = {0, 0, 0, 0};
  int ends[] = {1, INT32_MAX, 640, 3};
  int strides[] = {1, 2, 1, 1};
  auto begin = IndexTensor(begins);
  auto end = IndexTensor(ends);
  auto stride = IndexTensor(strides);
  const TensorC *inputs[] = {&input, &begin, &end, &stride};
  TensorC output = {};
  TensorC *outputs[] = {&output};
  StridedSliceParameter parameter = {};
  // Mask only axis 0 so axis 1 must use the explicit INT32_MAX end.
  parameter.begins_mask_ = kAxis0Mask;
  parameter.ends_mask_ = kAxis0Mask;

  const int ret = StridedSliceInferShape(inputs, 4, outputs, 1, &parameter.op_parameter_);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output.shape_size_, kRank);
  EXPECT_EQ(output.shape_[0], 1);
  EXPECT_EQ(output.shape_[1], 320);
  EXPECT_EQ(output.shape_[2], 640);
  EXPECT_EQ(output.shape_[3], 3);
}

TEST_F(StridedSliceInferTest, ClampEndAfterNewAxis) {
  TensorC input = {};
  input.shape_size_ = 2;
  SetShape(input.shape_, {5, 2}, input.shape_size_);
  input.data_type_ = kNumberTypeFloat32;
  input.format_ = Format_NHWC;

  // x[None, 0:5, 0:2]: the second slice index refers to the original first dimension.
  int begins[] = {0, 0, 0};
  int ends[] = {0, 5, 2};
  int strides[] = {1, 1, 1};
  auto begin = IndexTensor(begins);
  auto end = IndexTensor(ends);
  auto stride = IndexTensor(strides);
  const TensorC *inputs[] = {&input, &begin, &end, &stride};
  TensorC output = {};
  TensorC *outputs[] = {&output};
  StridedSliceParameter parameter = {};
  parameter.newAxisMask_ = 1;

  ASSERT_EQ(StridedSliceInferShape(inputs, 4, outputs, 1, &parameter.op_parameter_), NNACL_OK);
  ASSERT_EQ(output.shape_size_, 3);
  EXPECT_EQ(output.shape_[0], 1);
  EXPECT_EQ(output.shape_[1], 5);
  EXPECT_EQ(output.shape_[2], 2);
  EXPECT_EQ(parameter.ends_[1], 5);
}

}  // namespace mindspore
