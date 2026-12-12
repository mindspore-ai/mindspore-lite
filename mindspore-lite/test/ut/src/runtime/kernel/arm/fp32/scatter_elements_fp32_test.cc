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
#include "common/common_test.h"
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"
#include "nnacl_c/scatter_elements_parameter.h"

namespace mindspore {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_INPUT_PARAM_INVALID;
using mindspore::lite::RET_OK;
using mindspore::lite::RET_PARAM_INVALID;
using mindspore::lite::Tensor;

class TestScatterElementsFp32 : public mindspore::CommonTest {
 public:
  TestScatterElementsFp32() {}
};

namespace {
// Create the kernel through the real registry path so that registration,
// Prepare (including the single-thread constraint for duplicate indices) and
// Run are all exercised.
kernel::LiteKernel *CreateScatterElementsKernel(std::vector<lite::Tensor *> *inputs,
                                                std::vector<lite::Tensor *> *outputs, int axis, TypeId data_type,
                                                lite::InnerContext *ctx) {
  auto param = static_cast<ScatterElementsParameter *>(malloc(sizeof(ScatterElementsParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  memset(param, 0, sizeof(ScatterElementsParameter));
  param->axis_ = axis;

  ctx->thread_num_ = 4;  // Prepare() must force the scatter to single thread.
  if (ctx->Init() != RET_OK) {
    free(param);
    return nullptr;
  }
  param->op_parameter_.thread_num_ = ctx->thread_num_;

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, data_type, NHWC, schema::PrimitiveType_ScatterElements};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  if (creator == nullptr) {
    free(param);
    return nullptr;
  }
  return creator(*inputs, *outputs, reinterpret_cast<OpParameter *>(param), ctx, desc);
}
}  // namespace

// 2D case on axis 0: for each position (r, c) of indices, output[indices[r][c]][c]
// is replaced by updates[r][c].
TEST_F(TestScatterElementsFp32, Fp32Axis0) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));            // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {10, 20, 30, 40}));    // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<float> expect_result = {10, 40, 3, 30, 20, 6};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// A negative axis must be interpreted against the input rank: axis -2 equals
// axis 0 for a rank-2 input.
TEST_F(TestScatterElementsFp32, Fp32NegativeAxis) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));            // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {10, 20, 30, 40}));    // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, -2, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<float> expect_result = {10, 40, 3, 30, 20, 6};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// 2D case on axis 1, containing a duplicate index in the same row: with the
// single-threaded scatter the last update in index order deterministically wins.
TEST_F(TestScatterElementsFp32, Fp32Axis1DuplicateInRow) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {2, 0, 1, 1}));            // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {7, 8, 9, 10}));       // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 1, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(ctx->thread_num_, 4);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  // Duplicate indices rely on Prepare forcing the scatter to a single thread.
  ASSERT_EQ(kernel->op_parameter()->thread_num_, 1);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<float> expect_result = {8, 2, 7, 4, 10, 6};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

TEST_F(TestScatterElementsFp32, Int32Axis0) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));        // indices
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {10, 20, 30, 40}));    // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeInt32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<int> expect_result = {10, 40, 3, 30, 20, 6};
  ASSERT_EQ(0, CompareOutputData(static_cast<int *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// ONNX ScatterElements allows int64 indices (the common type produced by
// ONNX/PyTorch exports); the kernel must read them with the matching type.
TEST_F(TestScatterElementsFp32, Int64IndicesAxis0) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int64_t>(kNumberTypeInt64, {2, 2}, {0, 1, 1, 0}));        // indices (int64)
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {10, 20, 30, 40}));    // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<float> expect_result = {10, 40, 3, 30, 20, 6};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// Negative indices count from the end of the axis dimension.
TEST_F(TestScatterElementsFp32, Fp32NegativeIndices) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {1, 2, 3, 4}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {1, 2}, {-1, -2}));          // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {1, 2}, {5, 6}));        // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<float> expect_result = {1, 6, 5, 4};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// Out-of-range indices are illegal per the ONNX spec: the kernel must fail
// instead of silently skipping the update. Only the first invalid index (5) is
// evaluated because the kernel returns immediately; the lower bound
// (index < -axis_size) is covered by Fp32NegativeOutOfRangeIndexRejected.
TEST_F(TestScatterElementsFp32, Fp32OutOfRangeIndicesRejected) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {1, 2, 3, 4}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {1, 2}, {5, -3}));           // indices (both invalid)
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {1, 2}, {7, 8}));        // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_PARAM_INVALID);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// An index below -axis_size is rejected even without a positive overflow.
TEST_F(TestScatterElementsFp32, Fp32NegativeOutOfRangeIndexRejected) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {1, 2, 3, 4}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {1, 2}, {-3, 0}));           // indices (-3 invalid)
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {1, 2}, {7, 8}));        // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  ASSERT_EQ(kernel->Run(), RET_PARAM_INVALID);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// All indices point at the same element: with duplicate indices the result is
// defined by the sequential (single threaded) scatter, so the last update wins
// deterministically regardless of the thread number requested by the context.
TEST_F(TestScatterElementsFp32, Fp32DuplicateIndicesLastWins) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {4}, {1, 2, 3, 4}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {3}, {2, 2, 2}));         // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {3}, {5, 6, 7}));     // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {4}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(ctx->thread_num_, 4);
  ASSERT_EQ(kernel->Prepare(), RET_OK);
  // Duplicate indices rely on Prepare forcing the scatter to a single thread.
  ASSERT_EQ(kernel->op_parameter()->thread_num_, 1);
  ASSERT_EQ(kernel->Run(), RET_OK);

  std::vector<float> expect_result = {1, 2, 7, 4};
  ASSERT_EQ(0, CompareOutputData(static_cast<float *>(outputs[0]->data()), expect_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

TEST_F(TestScatterElementsFp32, AxisOutOfRange) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));            // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {10, 20, 30, 40}));    // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 2, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_ERROR);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

TEST_F(TestScatterElementsFp32, AxisNegativeOutOfRange) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));            // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 2}, {10, 20, 30, 40}));    // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, -3, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_ERROR);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

TEST_F(TestScatterElementsFp32, IndicesRankMismatch) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {4}, {0, 1, 1, 0}));               // indices (rank 1)
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {4}, {10, 20, 30, 40}));       // updates

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_ERROR);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

TEST_F(TestScatterElementsFp32, UpdateShapeMismatch) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));        // input_x
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));                  // indices
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {10, 20, 30, 40, 50, 60}));  // updates (wrong shape)

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_PARAM_INVALID);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

TEST_F(TestScatterElementsFp32, InputUpdateDtypeMismatch) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x (fp32)
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));            // indices
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {10, 20, 30, 40}));        // updates (int32)

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float>(kNumberTypeFloat32, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_INPUT_PARAM_INVALID);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// The kernel is registered for fp32/int32 only. With the fp16 registration
// removed, the registry must not hand out a kernel for fp16 graphs: the
// scheduler falls back to fp32 kernels with casts instead of selecting a
// kernel that would always fail at runtime.
TEST_F(TestScatterElementsFp32, Fp16NotRegistered) {
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat16, NHWC, schema::PrimitiveType_ScatterElements};
  ASSERT_EQ(lite::KernelRegistry::GetInstance()->GetCreator(desc), nullptr);
}

// If a kernel instance is constructed directly with fp16 data tensors anyway,
// Prepare() must reject it explicitly instead of misinterpreting the 2-byte
// data with the 4-byte element width used by the registered kernels.
TEST_F(TestScatterElementsFp32, Fp16DataPrepareRejected) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<int16_t>(kNumberTypeFloat16, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x (fp16)
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));              // indices
  inputs.push_back(CreateTensor<int16_t>(kNumberTypeFloat16, {2, 2}, {10, 20, 30, 40}));    // updates (fp16)

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<int16_t>(kNumberTypeFloat16, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_INPUT_PARAM_INVALID);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}

// int64 data/updates are not supported by this kernel: Prepare() must reject a
// directly constructed instance with an explicit input type error.
TEST_F(TestScatterElementsFp32, Int64DataPrepareRejected) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<int64_t>(kNumberTypeInt64, {2, 3}, {1, 2, 3, 4, 5, 6}));  // input_x (int64)
  inputs.push_back(CreateTensor<int>(kNumberTypeInt32, {2, 2}, {0, 1, 1, 0}));            // indices
  inputs.push_back(CreateTensor<int64_t>(kNumberTypeInt64, {2, 2}, {10, 20, 30, 40}));    // updates (int64)

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<int64_t>(kNumberTypeInt64, {2, 3}, {}));

  auto ctx = std::make_shared<lite::InnerContext>();
  auto *kernel = CreateScatterElementsKernel(&inputs, &outputs, 0, kNumberTypeFloat32, ctx.get());
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), RET_INPUT_PARAM_INVALID);
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}
}  // namespace mindspore
