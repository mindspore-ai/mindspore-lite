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
#include "nnacl_c/glu_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
const std::vector<int> kShape = {4, 4, 4, 8};
constexpr int kSplitDim = 3;
constexpr int kNegativeSplitDim = -1;
constexpr float kTolFp32 = 1e-4f;
constexpr float kTolFp16 = 2e-2f;
constexpr float kInputScale = 0.05f;
constexpr int kInputValueMod = 41;
constexpr int kInputValueCenter = 20;
constexpr int kInvalidAxis = 4;

OpParameter *CreateGluParam(int axis) {
  auto *param = reinterpret_cast<GluParameter *>(malloc(sizeof(GluParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(GluParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_GLU;
  param->axis_ = axis;
  return reinterpret_cast<OpParameter *>(param);
}

int TotalElems(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

float GenValue(int seed) { return (static_cast<float>(seed % kInputValueMod) - kInputValueCenter) * kInputScale; }

// GLU splits along axis into A/B and computes out = A * sigmoid(B).
void ComputeReference(const std::vector<float> &input, const std::vector<int> &shape, int split_dim,
                      std::vector<float> *output) {
  const int rank = static_cast<int>(shape.size());
  const int outer = std::accumulate(shape.begin(), shape.begin() + split_dim, 1, std::multiplies<int>());
  const int inner = std::accumulate(shape.begin() + split_dim + 1, shape.begin() + rank, 1, std::multiplies<int>());
  const int half = shape[split_dim] / 2;
  output->resize(static_cast<size_t>(outer) * half * inner);
  for (int o = 0; o < outer; ++o) {
    const int in_base = o * shape[split_dim] * inner;
    const int out_base = o * half * inner;
    for (int k = 0; k < half * inner; ++k) {
      const float a = input[in_base + k];
      const float b = input[in_base + half * inner + k];
      (*output)[out_base + k] = a / (1.0f + std::exp(-b));
    }
  }
}

std::vector<int> GluOutputShape() {
  auto shape = kShape;
  shape[kSplitDim] /= 2;
  return shape;
}

void CheckGluOutput(const void *data, TypeId dtype, float tol, const std::vector<float> &expected) {
  for (size_t i = 0; i < expected.size(); ++i) {
    const float actual = dtype == kNumberTypeFloat16 ? Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[i])
                                                     : reinterpret_cast<const float *>(data)[i];
    const float want = dtype == kNumberTypeFloat16 ? Fp16ToFp32(Fp32ToFp16(expected[i])) : expected[i];
    EXPECT_LE(std::fabs(actual - want), tol) << "i=" << i;
  }
}
}  // namespace

class TestDSP_GLU : public DSPCommonTest {
 public:
  void RunGluCase(TypeId dtype, int axis) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateGluParam(axis);
    ASSERT_NE(param, nullptr);

    const std::vector<int> out_shape = GluOutputShape();
    const int in_count = TotalElems(kShape);

    auto *input = new lite::Tensor(dtype, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    ASSERT_NE(output->MutableData(), nullptr);
    inputs.push_back(input);
    outputs.push_back(output);

    std::vector<float> in_values(in_count);
    for (int i = 0; i < in_count; ++i) {
      in_values[i] = GenValue(i + 1);
    }
    if (dtype == kNumberTypeFloat16) {
      for (int i = 0; i < in_count; ++i) {
        reinterpret_cast<uint16_t *>(input->MutableData())[i] = Fp32ToFp16(in_values[i]);
      }
    } else {
      std::memcpy(input->MutableData(), in_values.data(), in_values.size() * sizeof(float));
    }

    std::vector<float> expected;
    ComputeReference(in_values, kShape, kSplitDim, &expected);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_GLU};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
    CheckGluOutput(output->MutableData(), dtype, tol, expected);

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
    auto *param = CreateGluParam(axis);
    ASSERT_NE(param, nullptr);

    const std::vector<int> out_shape = GluOutputShape();
    auto *input = new lite::Tensor(kNumberTypeFloat32, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    inputs.push_back(input);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_GLU};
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

TEST_F(TestDSP_GLU, Glu_Fp32_Axis3) { RunGluCase(kNumberTypeFloat32, kSplitDim); }
TEST_F(TestDSP_GLU, Glu_Fp32_AxisNeg1) { RunGluCase(kNumberTypeFloat32, kNegativeSplitDim); }
TEST_F(TestDSP_GLU, Glu_Fp16_Axis3) { RunGluCase(kNumberTypeFloat16, kSplitDim); }
TEST_F(TestDSP_GLU, Glu_Fp16_AxisNeg1) { RunGluCase(kNumberTypeFloat16, kNegativeSplitDim); }
TEST_F(TestDSP_GLU, Glu_InvalidAxis_FallsBackToCpu) { ExpectRejected(kInvalidAxis); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
