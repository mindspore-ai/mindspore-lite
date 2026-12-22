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
#include <cstdint>
#include <vector>
#include "gtest/gtest.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/kernel.h"
#include "nnacl_c/kernel/reduce.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/reduce_parameter.h"
#include "nnacl_c/tensor_c.h"
#include "src/litert/allocator_dispatch.h"

namespace mindspore {
namespace {
constexpr int kTooManyAxes = MAX_SHAPE_SIZE + 4;
}  // namespace

TEST(ReducePrepareTest, RejectsAxesLongerThanStructCapacity) {
  TensorC input{};
  input.data_type_ = kNumberTypeFloat32;
  input.shape_size_ = 2;
  input.shape_[0] = 2;
  input.shape_[1] = 2;
  TensorC output{};
  output.data_type_ = kNumberTypeFloat32;
  output.shape_size_ = 1;
  output.shape_[0] = 2;
  std::vector<int32_t> axes_data(kTooManyAxes, 0);
  TensorC axes{};
  axes.data_type_ = kNumberTypeInt32;
  axes.shape_size_ = 1;
  axes.shape_[0] = kTooManyAxes;
  axes.data_ = axes_data.data();
  TensorC *inputs[] = {&input, &axes};
  TensorC *outputs[] = {&output};

  ReduceParameter param{};
  param.op_parameter_.type_ = PrimType_ReduceFusion;
  param.op_parameter_.thread_num_ = 1;
  KernelBase *kernel =
    CreateKernel(reinterpret_cast<OpParameter *>(&param), inputs, 2, outputs, 1, kNumberTypeFloat32, nullptr);
  ASSERT_NE(kernel, nullptr);

  EXPECT_NE(kernel->Prepare(kernel), NNACL_OK);
  kernel->Release(kernel);
  MSLiteFree(kernel);
}
}  // namespace mindspore
