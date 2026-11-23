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
#include <functional>
#include <numeric>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/softmax_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
const std::vector<int> kShape = {2, 4, 8};
constexpr int kAxisLast = 2;
constexpr int kAxisMiddle = 1;
constexpr int kAxisNegOne = -1;
constexpr int kInvalidAxis = 3;
constexpr int kInvalidNegAxis = -2;
constexpr float kTolFp32 = 1e-3f;
constexpr float kTolFp16 = 1e-2f;
constexpr float kInputScale = 0.25f;
constexpr int kInputValueMod = 17;
constexpr int kInputValueCenter = 8;

OpParameter *CreateParam(int axis) {
  auto *param = reinterpret_cast<SoftmaxParameter *>(malloc(sizeof(SoftmaxParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(SoftmaxParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_LogSoftmax;
  param->axis_ = axis;
  return reinterpret_cast<OpParameter *>(param);
}

int TotalElems(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

float GenValue(int seed) { return (static_cast<float>(seed % kInputValueMod) - kInputValueCenter) * kInputScale; }

// Numerically stable log-softmax along axis: x - max - log(sum(exp(x - max))).
void ComputeReference(const std::vector<float> &input, const std::vector<int> &shape, int axis,
                      std::vector<float> *output) {
  const int rank = static_cast<int>(shape.size());
  int outer = 1;
  int inner = 1;
  for (int i = 0; i < axis; ++i) {
    outer *= shape[i];
  }
  for (int i = axis + 1; i < rank; ++i) {
    inner *= shape[i];
  }
  const int axis_size = shape[axis];
  output->resize(input.size());
  for (int o = 0; o < outer; ++o) {
    for (int i = 0; i < inner; ++i) {
      const size_t base = static_cast<size_t>(o) * axis_size * inner + i;
      double max_val = -1e30;
      for (int a = 0; a < axis_size; ++a) {
        max_val = std::max(max_val, static_cast<double>(input[base + static_cast<size_t>(a) * inner]));
      }
      double sum = 0.0;
      for (int a = 0; a < axis_size; ++a) {
        sum += std::exp(static_cast<double>(input[base + static_cast<size_t>(a) * inner]) - max_val);
      }
      const double log_sum = std::log(sum);
      for (int a = 0; a < axis_size; ++a) {
        const size_t idx = base + static_cast<size_t>(a) * inner;
        (*output)[idx] = static_cast<float>(static_cast<double>(input[idx]) - max_val - log_sum);
      }
    }
  }
}

void CheckOutput(const void *data, TypeId dtype, float tol, const std::vector<float> &expected) {
  for (size_t i = 0; i < expected.size(); ++i) {
    const float actual = dtype == kNumberTypeFloat16 ? Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[i])
                                                     : reinterpret_cast<const float *>(data)[i];
    const float want = dtype == kNumberTypeFloat16 ? Fp16ToFp32(Fp32ToFp16(expected[i])) : expected[i];
    EXPECT_LE(std::fabs(actual - want), tol) << "i=" << i;
  }
}
}  // namespace

class TestDSP_LogSoftmax : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, int axis) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(axis);
    ASSERT_NE(param, nullptr);

    const int count = TotalElems(kShape);
    auto *input = new lite::Tensor(dtype, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_TRUE(input->MutableData() != nullptr && output->MutableData() != nullptr);
    inputs.push_back(input);
    outputs.push_back(output);

    std::vector<float> in_values(count);
    for (int i = 0; i < count; ++i) {
      in_values[i] = GenValue(i + 1);
    }
    if (dtype == kNumberTypeFloat16) {
      for (int i = 0; i < count; ++i) {
        reinterpret_cast<uint16_t *>(input->MutableData())[i] = Fp32ToFp16(in_values[i]);
      }
    } else {
      std::memcpy(input->MutableData(), in_values.data(), in_values.size() * sizeof(float));
    }

    const int axis_norm = axis >= 0 ? axis : static_cast<int>(kShape.size()) + axis;
    std::vector<float> expected;
    ComputeReference(in_values, kShape, axis_norm, &expected);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LogSoftmax};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
    CheckOutput(output->MutableData(), dtype, tol, expected);

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectRejected(int axis) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(axis);
    ASSERT_NE(param, nullptr);

    auto *input = new lite::Tensor(kNumberTypeFloat32, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    inputs.push_back(input);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_LogSoftmax};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_LogSoftmax, LogSoftmax_Fp32_LastAxis) { RunCase(kNumberTypeFloat32, kAxisLast); }
TEST_F(TestDSP_LogSoftmax, LogSoftmax_Fp32_MiddleAxis) { RunCase(kNumberTypeFloat32, kAxisMiddle); }
TEST_F(TestDSP_LogSoftmax, LogSoftmax_Fp32_NegAxis) { RunCase(kNumberTypeFloat32, kAxisNegOne); }
TEST_F(TestDSP_LogSoftmax, LogSoftmax_Fp16_LastAxis) { RunCase(kNumberTypeFloat16, kAxisLast); }
TEST_F(TestDSP_LogSoftmax, LogSoftmax_Fp16_MiddleAxis) { RunCase(kNumberTypeFloat16, kAxisMiddle); }
TEST_F(TestDSP_LogSoftmax, LogSoftmax_InvalidAxis_FallsBackToCpu) { ExpectRejected(kInvalidAxis); }
TEST_F(TestDSP_LogSoftmax, LogSoftmax_InvalidNegAxis_FallsBackToCpu) { ExpectRejected(kInvalidNegAxis); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
