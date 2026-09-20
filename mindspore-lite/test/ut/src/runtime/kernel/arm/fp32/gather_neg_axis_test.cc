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
#include "common/common_test.h"
#include "src/litert/kernel_registry.h"

namespace mindspore {
using mindspore::lite::Tensor;

class TestGatherNegAxis : public mindspore::CommonTest {
 public:
  TestGatherNegAxis() {}
};

namespace {
// The Gather CPU kernel is an nnacl C kernel: create it through the full
// registry dispatch (GetLiteKernel falls back to the nnacl C kernel registry),
// like the scheduler does. The axis is passed as the third (const) input
// tensor, mirroring the populate flow.
kernel::LiteKernel *CreateGatherKernel(std::vector<lite::Tensor *> *inputs, std::vector<lite::Tensor *> *outputs,
                                       lite::InnerContext *ctx) {
  ctx->thread_num_ = 2;
  if (ctx->Init() != RET_OK) {
    return nullptr;
  }

  auto param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  memset(param, 0, sizeof(OpParameter));
  param->type_ = PrimType_Gather;
  param->thread_num_ = ctx->thread_num_;

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Gather};
  auto *kernel = lite::KernelRegistry::GetInstance()->GetLiteKernel(*inputs, *outputs, ctx, &desc, param);
  if (kernel == nullptr) {
    // No kernel took ownership of param on the registry-miss path.
    free(param);
  }
  return kernel;
}
}  // namespace

// A negative axis counts from the end of the input rank: axis -1 on a rank-3
// input gathers along the last dimension.
TEST_F(TestGatherNegAxis, Fp32Rank3AxisMinus1) {
  std::vector<lite::Tensor *> inputs;
  // data: data[o][j][k] = o * 100 + j * 10 + k
  inputs.push_back(
    CreateTensor<float>(kNumberTypeFloat32, {2, 3, 2}, {0, 1, 10, 11, 20, 21, 100, 101, 110, 111, 120, 121}));  // data
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {4}, {0, 1, 1, -1}));                             // indices
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {1}, {-1}, NHWC, lite::Category::CONST_TENSOR));  // axis

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3, 4}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateGatherKernel(&inputs, &outputs, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  // indices {0, 1, 1, -1} normalize to {0, 1, 1, 1} along the last dim (size 2)
  std::vector<float> expect_result = {0,   1,   1,   1,   10,  11,  11,  11,  20,  21,  21,  21,
                                      100, 101, 101, 101, 110, 111, 111, 111, 120, 121, 121, 121};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// Regression test: InitGatherDynamicStatus must not normalize the axis in
// place. After a Resize with a changed input rank, the original negative axis
// still has to be interpreted against the new rank (here axis -1 again maps to
// the last dimension of the rank-2 input). With the in-place normalization the
// stale axis made Resize fail with NNACL_GATHER_AXIS_INVALID.
TEST_F(TestGatherNegAxis, Fp32AxisMinus1AfterRankChange) {
  std::vector<lite::Tensor *> inputs;
  // data: rank-3 at first, later resized to rank-2 (the first 6 elements)
  inputs.push_back(
    CreateTensor<float>(kNumberTypeFloat32, {2, 3, 2}, {0, 1, 10, 11, 20, 21, 100, 101, 110, 111, 120, 121}));  // data
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {4}, {0, 1, 1, -1}));                             // indices
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {1}, {-1}, NHWC, lite::Category::CONST_TENSOR));  // axis

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3, 4}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateGatherKernel(&inputs, &outputs, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  // Change the input rank from 3 to 2 (shape {3, 2} uses the first 6 elements)
  // and resize the kernel like a dynamic-shape session does.
  inputs[0]->set_shape({3, 2});
  outputs[0]->set_shape({3, 4});
  ASSERT_EQ(kernel->ReSize(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  // axis -1 on the rank-2 input gathers along its last dimension (size 2)
  std::vector<float> expect_result = {0, 1, 1, 1, 10, 11, 11, 11, 20, 21, 21, 21};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}
}  // namespace mindspore
