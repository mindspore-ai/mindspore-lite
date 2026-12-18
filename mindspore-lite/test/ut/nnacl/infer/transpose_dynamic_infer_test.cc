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
#include "nnacl_c/infer/transpose_infer.h"

namespace {
TEST(TransposeDynamicInferTest, DeferFormatTransposeUntilInputShapeIsKnown) {
  TensorC input{};
  input.format_ = Format_NCHW;
  input.shape_size_ = 1;
  input.shape_[0] = -1;
  int32_t axes[] = {0, 2, 3, 1};
  TensorC perm{};
  perm.shape_size_ = 1;
  perm.shape_[0] = 4;
  perm.data_type_ = kNumberTypeInt32;
  perm.data_ = axes;
  const TensorC *inputs[] = {&input, &perm};
  TensorC output{};
  TensorC *outputs[] = {&output};
  TransposeParameter param{};
  auto infer = [&]() { return TransposeInferShape(inputs, 2, outputs, 1, &param.op_parameter_); };

  EXPECT_EQ(infer(), NNACL_INFER_INVALID);
  EXPECT_EQ(output.format_, Format_NHWC);
  input.shape_[0] = 2;
  ASSERT_EQ(infer(), NNACL_OK);
  EXPECT_EQ(output.shape_size_, 1);
  EXPECT_EQ(output.shape_[0], 2);
  input.shape_size_ = 4;
  input.shape_[0] = 1;
  input.shape_[1] = 2;
  input.shape_[2] = 3;
  input.shape_[3] = 4;
  ASSERT_EQ(infer(), NNACL_OK);
  EXPECT_EQ(output.shape_size_, 4);
  EXPECT_EQ(output.shape_[1], 3);
  EXPECT_EQ(output.shape_[2], 4);
  EXPECT_EQ(output.shape_[3], 2);
  axes[3] = 2;
  EXPECT_EQ(infer(), NNACL_ERR);
  axes[3] = -1;
  EXPECT_EQ(infer(), NNACL_ERR);
}

TEST(TransposeDynamicInferTest, KeepMatrixShapeForFormatConversion) {
  TensorC input{};
  input.shape_size_ = 2;
  input.shape_[0] = 2;
  input.shape_[1] = 12;
  TensorC perm{};
  perm.shape_size_ = 1;
  perm.shape_[0] = 4;
  perm.data_type_ = kNumberTypeInt32;
  const TensorC *inputs[] = {&input, &perm};
  TensorC output{};
  TensorC *outputs[] = {&output};
  TransposeParameter param{};
  auto infer = [&]() { return TransposeInferShape(inputs, 2, outputs, 1, &param.op_parameter_); };

  int32_t to_nhwc[] = {0, 2, 3, 1};
  input.format_ = Format_NCHW;
  perm.data_ = to_nhwc;
  ASSERT_EQ(infer(), NNACL_OK);
  EXPECT_EQ(output.format_, Format_NHWC);
  ASSERT_EQ(output.shape_size_, 2);
  EXPECT_EQ(output.shape_[0], 2);
  EXPECT_EQ(output.shape_[1], 12);

  int32_t to_nchw[] = {0, 3, 1, 2};
  input.format_ = Format_NHWC;
  perm.data_ = to_nchw;
  ASSERT_EQ(infer(), NNACL_OK);
  EXPECT_EQ(output.format_, Format_NCHW);
  ASSERT_EQ(output.shape_size_, 2);
  EXPECT_EQ(output.shape_[0], 2);
  EXPECT_EQ(output.shape_[1], 12);

  int32_t unrelated[] = {1, 0, 2, 3};
  perm.data_ = unrelated;
  EXPECT_EQ(infer(), NNACL_TRANSPOSE_PERM_DIMS_INVALID);
}

}  // namespace
