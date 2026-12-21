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
#include <memory>
#include <vector>
#include "common/common_test.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"

namespace mindspore {
namespace {
struct DivTensorSpec {
  std::vector<int> shape;
  std::vector<int8_t> data;
  lite::LiteQuantParam quant;
};

void RunDivInt8Kernel(DivTensorSpec in0, DivTensorSpec in1, const std::vector<int> &out_shape,
                      const lite::LiteQuantParam &out_quant, int thread_num, std::vector<int8_t> *out_data) {
  ASSERT_NE(out_data, nullptr);
  lite::Tensor in_tensor0(kNumberTypeInt8, in0.shape);
  lite::Tensor in_tensor1(kNumberTypeInt8, in1.shape);
  lite::Tensor out_tensor(kNumberTypeInt8, out_shape);

  in_tensor0.set_data(in0.data.data());
  in_tensor1.set_data(in1.data.data());
  out_tensor.set_data(out_data->data());

  in_tensor0.AddQuantParam(in0.quant);
  in_tensor1.AddQuantParam(in1.quant);
  out_tensor.AddQuantParam(out_quant);

  std::vector<lite::Tensor *> inputs = {&in_tensor0, &in_tensor1};
  std::vector<lite::Tensor *> outputs = {&out_tensor};

  auto *parameter = new (std::nothrow) ArithmeticParameter();
  ASSERT_NE(parameter, nullptr);
  parameter->op_parameter_.type_ = schema::PrimitiveType_DivFusion;
  parameter->op_parameter_.thread_num_ = thread_num;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeInt8, NHWC, schema::PrimitiveType_DivFusion};

  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);

  auto ctx = std::make_shared<lite::InnerContext>();
  ctx->thread_num_ = thread_num;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(parameter), ctx.get(), desc);
  ASSERT_NE(kernel, nullptr);

  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  in_tensor0.set_data(nullptr);
  in_tensor1.set_data(nullptr);
  out_tensor.set_data(nullptr);
  delete kernel;
}
}  // namespace

class TestQuantizedDiv : public mindspore::CommonTest {
 public:
  TestQuantizedDiv() = default;
};

// 5 elements with 4 threads: stride = UP_DIV(5, 4) = 2.
// task 2 has count = 1 (offset 2*stride=4 vs buggy 2*count=2), task 3 has count = -1.
TEST_F(TestQuantizedDiv, MultiThreadTailElement) {
  const std::vector<int> shape = {5};
  const std::vector<int8_t> in0 = {79, -128, 82, 127, 111};
  const std::vector<int8_t> in1 = {94, 32, -128, 127, 32};
  const lite::LiteQuantParam q0 = {0.0117442, 119};
  const lite::LiteQuantParam q1 = {0.0045615, -27};
  const lite::LiteQuantParam qo = {0.0458528, 107};

  std::vector<int8_t> expected(5, 0);
  RunDivInt8Kernel({shape, in0, q0}, {shape, in1, q1}, shape, qo, 1, &expected);
  ASSERT_NE(expected[4], 0);

  std::vector<int8_t> actual(5, 0);
  RunDivInt8Kernel({shape, in0, q0}, {shape, in1, q1}, shape, qo, 4, &actual);
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i], expected[i]) << "mismatch at index " << i;
  }
}

// Broadcast path (broadcast_ == true, div_scalar_ == false) with 5 elements and 4 threads.
TEST_F(TestQuantizedDiv, BroadcastMultiThreadSmallElements) {
  const std::vector<int> in0_shape = {1, 1};
  const std::vector<int> in1_shape = {1, 5};
  const std::vector<int> out_shape = {1, 5};
  const std::vector<int8_t> in0 = {80};
  const std::vector<int8_t> in1 = {40, -40, 20, -20, 10};
  const lite::LiteQuantParam q0 = {0.01, 0};
  const lite::LiteQuantParam q1 = {0.01, 0};
  const lite::LiteQuantParam qo = {0.1, 0};

  std::vector<int8_t> expected(5, 0);
  RunDivInt8Kernel({in0_shape, in0, q0}, {in1_shape, in1, q1}, out_shape, qo, 1, &expected);
  ASSERT_NE(expected[4], 0);

  std::vector<int8_t> actual(5, 0);
  RunDivInt8Kernel({in0_shape, in0, q0}, {in1_shape, in1, q1}, out_shape, qo, 4, &actual);
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i], expected[i]) << "mismatch at index " << i;
  }
}

// Scalar divisor path (div_scalar_ == true) with thread_num > element_num and non-positive tail count.
TEST_F(TestQuantizedDiv, ScalarMultiThreadCountNonPositive) {
  const std::vector<int> in0_shape = {5};
  const std::vector<int> in1_shape = {1};
  const std::vector<int> out_shape = {5};
  const std::vector<int8_t> in0 = {80, -60, 40, -20, 100};
  const std::vector<int8_t> in1 = {20};
  const lite::LiteQuantParam q0 = {0.01, 0};
  const lite::LiteQuantParam q1 = {0.01, 0};
  const lite::LiteQuantParam qo = {0.1, 0};

  std::vector<int8_t> expected(5, 0);
  RunDivInt8Kernel({in0_shape, in0, q0}, {in1_shape, in1, q1}, out_shape, qo, 1, &expected);
  ASSERT_NE(expected[4], 0);

  std::vector<int8_t> actual(5, 0);
  RunDivInt8Kernel({in0_shape, in0, q0}, {in1_shape, in1, q1}, out_shape, qo, 4, &actual);
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i], expected[i]) << "mismatch at index " << i;
  }

  // Fewer elements than threads: multiple tasks hit count <= 0.
  const std::vector<int> small_shape = {2};
  const std::vector<int8_t> small_in0 = {60, -40};
  std::vector<int8_t> small_expected(2, 0);
  RunDivInt8Kernel({small_shape, small_in0, q0}, {in1_shape, in1, q1}, small_shape, qo, 1, &small_expected);
  std::vector<int8_t> small_actual(2, 0);
  RunDivInt8Kernel({small_shape, small_in0, q0}, {in1_shape, in1, q1}, small_shape, qo, 4, &small_actual);
  for (size_t i = 0; i < small_actual.size(); ++i) {
    EXPECT_EQ(small_actual[i], small_expected[i]) << "mismatch at index " << i;
  }
}
}  // namespace mindspore
