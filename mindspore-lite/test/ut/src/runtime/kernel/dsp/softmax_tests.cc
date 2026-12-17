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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/softmax_parameter.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 2e-2f;
// The exponents span both signs, so a missing max subtraction shows up as an overflow.
constexpr int kValueModulus = 23;
constexpr int kValueOffset = 11;
constexpr float kValueStep = 0.15f;
constexpr int kAxisRank = 2;
constexpr int kDimension0 = 3;
constexpr int kDimension1 = 4;

float InputValue(int index) { return static_cast<float>(index % kValueModulus - kValueOffset) * kValueStep; }

void StoreValue(lite::Tensor *tensor, int index, TypeId dtype, float value) {
  if (dtype == kNumberTypeFloat32) {
    reinterpret_cast<float *>(tensor->MutableData())[index] = value;
    return;
  }
  reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
}

float LoadValue(const lite::Tensor *tensor, int index, TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return reinterpret_cast<const float *>(tensor->data())[index];
  }
  return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
}

// Softmax along the given axis of a tensor: the axes before it are outer planes, the axes after it are inner
// positions that are normalised independently.
std::vector<float> ReferenceSoftmax(const std::vector<float> &data, const std::vector<int> &shape, int axis) {
  const int rank = static_cast<int>(shape.size());
  if (axis < 0) {
    axis += rank;
  }
  int outer_size = 1;
  for (int i = 0; i < axis; ++i) {
    outer_size *= shape[static_cast<size_t>(i)];
  }
  int inner_size = 1;
  for (int i = axis + 1; i < rank; ++i) {
    inner_size *= shape[static_cast<size_t>(i)];
  }
  const int axis_size = shape[static_cast<size_t>(axis)];
  std::vector<float> out(data.size());
  for (int o = 0; o < outer_size; ++o) {
    for (int in = 0; in < inner_size; ++in) {
      float max_value = data[static_cast<size_t>((o * axis_size) * inner_size + in)];
      for (int a = 1; a < axis_size; ++a) {
        max_value = std::max(max_value, data[static_cast<size_t>((o * axis_size + a) * inner_size + in)]);
      }
      float sum = 0.0f;
      for (int a = 0; a < axis_size; ++a) {
        const size_t index = static_cast<size_t>((o * axis_size + a) * inner_size + in);
        out[index] = std::exp(data[index] - max_value);
        sum += out[index];
      }
      for (int a = 0; a < axis_size; ++a) {
        out[static_cast<size_t>((o * axis_size + a) * inner_size + in)] /= sum;
      }
    }
  }
  return out;
}
}  // namespace

class TestDSP_Softmax : public DSPCommonTest {
 public:
  // One pass along the last axis of a two-dimensional tensor.
  void RunCase(TypeId dtype, int axis, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SoftmaxParameter *>(malloc(sizeof(SoftmaxParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SoftmaxParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Softmax;
    param->axis_ = axis;

    const std::vector<int> shape = {kDimension0, kDimension1};
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    std::vector<float> values(static_cast<size_t>(kDimension0 * kDimension1));
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = InputValue(static_cast<int>(i));
      StoreValue(input, static_cast<int>(i), dtype, values[i]);
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Softmax};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = ReferenceSoftmax(values, shape, axis);
    for (size_t i = 0; i < values.size(); ++i) {
      const float got = LoadValue(output, static_cast<int>(i), dtype);
      ASSERT_LE(std::fabs(got - expected[i]), tolerance) << "softmax differs at element " << i;
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  // A description the kernel turns down: an axis past the rank names nothing.
  void ExpectRejected(int axis) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SoftmaxParameter *>(malloc(sizeof(SoftmaxParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SoftmaxParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Softmax;
    param->axis_ = axis;

    inputs.push_back(
      new lite::Tensor(kNumberTypeFloat32, {kDimension0, kDimension1}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(
      new lite::Tensor(kNumberTypeFloat32, {kDimension0, kDimension1}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Softmax};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Softmax, Fp32_LastAxis) { RunCase(kNumberTypeFloat32, kAxisRank - 1, kFp32ErrBound); }
// A non-last axis has inner positions: each of them is normalised separately and the sum buffer holds
// outer_size * inner_size entries.
TEST_F(TestDSP_Softmax, Fp32_FirstAxisWithInner) { RunCase(kNumberTypeFloat32, 0, kFp32ErrBound); }
TEST_F(TestDSP_Softmax, Fp16_NegativeAxis) { RunCase(kNumberTypeFloat16, -1, kFp16ErrBound); }
// An axis past the rank names nothing.
TEST_F(TestDSP_Softmax, AxisBeyondRankIsRejected) { ExpectRejected(kAxisRank); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
