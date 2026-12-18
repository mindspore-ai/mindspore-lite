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
#include <vector>
#include "gtest/gtest.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/kernel.h"
#include "nnacl_c/kernel/pad.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/pad_parameter.h"
#include "nnacl_c/tensor_c.h"
#include "src/litert/allocator_dispatch.h"

namespace mindspore {
TEST(PadEdgeTest, ZeroInputDimRejected) {
  TensorC input{};
  input.data_type_ = kNumberTypeFloat32;
  input.shape_size_ = 2;
  input.shape_[0] = 0;
  input.shape_[1] = 2;
  std::vector<float> input_buf(8, 0.25f);
  // Keep the negative flatten index produced by the edge path inside the
  // allocation so the pre-fix run fails the assertion instead of crashing.
  input.data_ = input_buf.data() + 4;
  const int32_t paddings_data[4] = {1, 1, 0, 0};
  TensorC paddings{};
  paddings.data_type_ = kNumberTypeInt32;
  paddings.shape_size_ = 1;
  paddings.shape_[0] = 4;
  paddings.data_ = const_cast<int32_t *>(paddings_data);
  TensorC output{};
  output.data_type_ = kNumberTypeFloat32;
  output.shape_size_ = 2;
  output.shape_[0] = 2;
  output.shape_[1] = 2;
  std::vector<float> output_buf(4, 0.0f);
  output.data_ = output_buf.data();
  TensorC *inputs[] = {&input, &paddings};
  TensorC *outputs[] = {&output};

  PadParameter param{};
  param.op_parameter_.type_ = PrimType_PadFusion;
  param.op_parameter_.thread_num_ = 1;
  param.pad_mode_ = PaddingMode_Mode_Reserved;  // Falls through to the edge path in PadHandleMirrorPad.
  param.padding_length = 4;
  KernelBase *kernel =
    CreateKernel(reinterpret_cast<OpParameter *>(&param), inputs, 2, outputs, 1, kNumberTypeFloat32, nullptr);
  ASSERT_NE(kernel, nullptr);

  int ret = kernel->Prepare(kernel);
  if (ret == NNACL_OK) {
    ret = kernel->Resize(kernel);
  }
  if (ret == NNACL_OK) {
    ret = kernel->Compute(kernel);
  }
  EXPECT_NE(ret, NNACL_OK);

  kernel->Release(kernel);
  MSLiteFree(kernel);
}
}  // namespace mindspore
