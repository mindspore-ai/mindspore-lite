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
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/affine_parameter.h"
#include "nnacl_c/matmul_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kA = 32;
constexpr int kB = 16;
constexpr int kC = 4;
constexpr int kO = 8;
constexpr int kRows = kA - kC + 1;
constexpr int kDim = kB * kC;
constexpr int kContext[kC] = {-1, 0, 1, 2};
constexpr float kTolFp32 = 1e-3f;
constexpr float kTolFp16 = 1e-2f;
constexpr float kValScale = 0.01f;
constexpr int kInputValueMod = 200;
constexpr int kInputValueCenter = 100;
constexpr int kColDimIdx = 2;

enum InvalidCase { kOutputShape, kActivation, kBiasShape, kWeightDtype, kNonConsecutiveContext };

OpParameter *CreateAffineParam(int activation) {
  auto *affine = reinterpret_cast<AffineParameter *>(malloc(sizeof(AffineParameter)));
  if (affine == nullptr) {
    return nullptr;
  }
  std::memset(affine, 0, sizeof(AffineParameter));
  affine->op_parameter_.type_ = schema::PrimitiveType_Affine;
  affine->context_size_ = kC;
  int *context = reinterpret_cast<int *>(malloc(sizeof(int) * kC));
  if (context == nullptr) {
    free(affine);
    return nullptr;
  }
  for (int i = 0; i < kC; ++i) {
    context[i] = kContext[i];
  }
  affine->context_ = context;
  affine->output_dim_ = kDim;
  affine->activation_type_ = activation;
  auto *matmul = reinterpret_cast<MatMulParameter *>(malloc(sizeof(MatMulParameter)));
  if (matmul == nullptr) {
    free(context);
    free(affine);
    return nullptr;
  }
  std::memset(matmul, 0, sizeof(MatMulParameter));
  affine->matmul_parameter_ = matmul;
  return reinterpret_cast<OpParameter *>(affine);
}

float GenValue(int seed) { return (static_cast<float>(seed % kInputValueMod) - kInputValueCenter) * kValScale; }

// Reference activations limited to the types exercised by the DSP affine kernel tests.
float Activate(int activation, float x) {
  switch (static_cast<schema::ActivationType>(activation)) {
    case schema::ActivationType_RELU:
      return x > 0.0f ? x : 0.0f;
    case schema::ActivationType_RELU6: {
      const float relu = x > 0.0f ? x : 0.0f;
      return relu < 6.0f ? relu : 6.0f;
    }
    case schema::ActivationType_SIGMOID:
      return 1.0f / (1.0f + std::exp(-x));
    case schema::ActivationType_TANH: {
      const float clamped = x > 5.0f ? 5.0f : (x < -5.0f ? -5.0f : x);
      return std::tanh(clamped);
    }
    case schema::ActivationType_SWISH:
      return x / (1.0f + std::exp(-x));
    case schema::ActivationType_HSWISH: {
      float clamped = x + 3.0f;
      clamped = clamped < 0.0f ? 0.0f : (clamped > 6.0f ? 6.0f : clamped);
      return x * clamped / 6.0f;
    }
    case schema::ActivationType_HSIGMOID: {
      float clamped = x + 3.0f;
      clamped = clamped < 0.0f ? 0.0f : (clamped > 6.0f ? 6.0f : clamped);
      return clamped / 6.0f;
    }
    case schema::ActivationType_SOFTPLUS: {
      const float clamped = x > 88.0f ? 88.0f : x;
      return std::log1p(std::exp(clamped));
    }
    default:
      return x;
  }
}

void FillInputs(lite::Tensor *input0, lite::Tensor *input1, lite::Tensor *bias, TypeId dtype, std::vector<float> *in0,
                std::vector<float> *in1, std::vector<float> *in_bias) {
  in0->resize(kA * kB);
  in1->resize(kDim * kO);
  in_bias->resize(kRows * kO);
  for (int i = 0; i < kA * kB; ++i) {
    (*in0)[i] = GenValue(i + 1);
  }
  for (int i = 0; i < kDim * kO; ++i) {
    (*in1)[i] = GenValue(i * 7 + 3);
  }
  for (int j = 0; j < kO; ++j) {
    const float v = GenValue(j * 11 + 5);
    for (int r = 0; r < kRows; ++r) {
      (*in_bias)[r * kO + j] = v;
    }
  }
  if (dtype == kNumberTypeFloat16) {
    for (int i = 0; i < kA * kB; ++i) {
      reinterpret_cast<uint16_t *>(input0->MutableData())[i] = Fp32ToFp16((*in0)[i]);
    }
    for (int i = 0; i < kDim * kO; ++i) {
      reinterpret_cast<uint16_t *>(input1->MutableData())[i] = Fp32ToFp16((*in1)[i]);
    }
    for (int i = 0; i < kRows * kO; ++i) {
      reinterpret_cast<uint16_t *>(bias->MutableData())[i] = Fp32ToFp16((*in_bias)[i]);
    }
  } else {
    std::memcpy(input0->MutableData(), in0->data(), in0->size() * sizeof(float));
    std::memcpy(input1->MutableData(), in1->data(), in1->size() * sizeof(float));
    std::memcpy(bias->MutableData(), in_bias->data(), in_bias->size() * sizeof(float));
  }
}

float ReferenceValue(int r, int j, int activation, const std::vector<float> &in0, const std::vector<float> &in1,
                     const std::vector<float> &in_bias) {
  double acc = 0.0;
  for (int off = 0; off < kC; ++off) {
    const int src_row = r - kContext[0] + kContext[off];
    for (int col = 0; col < kB; ++col) {
      acc += static_cast<double>(in0[src_row * kB + col]) * in1[(off * kB + col) * kO + j];
    }
  }
  return Activate(activation, static_cast<float>(acc + in_bias[r * kO + j]));
}

float ReadOutput(const void *data, TypeId dtype, int index) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
  }
  return reinterpret_cast<const float *>(data)[index];
}

float Quantize(float value, TypeId dtype) {
  return dtype == kNumberTypeFloat16 ? Fp16ToFp32(Fp32ToFp16(value)) : value;
}

void CheckOutput(const void *data, TypeId dtype, int activation, float tol, const std::vector<float> &in0,
                 const std::vector<float> &in1, const std::vector<float> &in_bias, bool increment = false) {
  for (int r = 0; r < kRows; ++r) {
    for (int j = 0; j < kO; ++j) {
      // Incremental run shifts the previous window up by one row and recomputes the last row.
      const int ref_row = increment && r < kRows - 1 ? r + 1 : r;
      float expected = Quantize(ReferenceValue(ref_row, j, activation, in0, in1, in_bias), dtype);
      const float actual = ReadOutput(data, dtype, r * kO + j);
      EXPECT_LE(std::fabs(actual - expected), tol) << "r=" << r << " j=" << j << " increment=" << increment;
    }
  }
}
}  // namespace

class TestDSP_Affine : public DSPCommonTest {
 public:
  void RunAffineCase(TypeId dtype, int activation) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = CreateAffineParam(activation);
    ASSERT_NE(param, nullptr);

    auto *input0 = new lite::Tensor(dtype, {1, kA, kB}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *input1 = new lite::Tensor(dtype, {1, kDim, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *bias = new lite::Tensor(dtype, {1, kRows, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, {1, kRows, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    for (auto *t : {input0, input1, bias, output}) {
      ASSERT_EQ(lite::RET_OK, t->MallocData(allocator_));
      ASSERT_NE(t->MutableData(), nullptr);
    }
    inputs.push_back(input0);
    inputs.push_back(input1);
    inputs.push_back(bias);
    outputs.push_back(output);

    std::vector<float> in0;
    std::vector<float> in1;
    std::vector<float> in_bias;
    FillInputs(input0, input1, bias, dtype, &in0, &in1, &in_bias);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Affine};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
    CheckOutput(output->MutableData(), dtype, activation, tol, in0, in1, in_bias);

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

  void RunAffineIncrementCase(TypeId dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateAffineParam(schema::ActivationType_NO_ACTIVATION);
    ASSERT_NE(param, nullptr);

    auto *input0 = new lite::Tensor(dtype, {1, kA, kB}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *input1 = new lite::Tensor(dtype, {1, kDim, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *bias = new lite::Tensor(dtype, {1, kRows, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, {1, kRows, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    for (auto *t : {input0, input1, bias, output}) {
      ASSERT_EQ(lite::RET_OK, t->MallocData(allocator_));
    }
    inputs = {input0, input1, bias};
    outputs = {output};

    std::vector<float> in0;
    std::vector<float> in1;
    std::vector<float> in_bias;
    FillInputs(input0, input1, bias, dtype, &in0, &in1, &in_bias);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Affine};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    CheckOutput(output->MutableData(), dtype, schema::ActivationType_NO_ACTIVATION, tol, in0, in1, in_bias, false);
    // Second run with the same input must take the incremental path: window shifts up by one row.
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    CheckOutput(output->MutableData(), dtype, schema::ActivationType_NO_ACTIVATION, tol, in0, in1, in_bias, true);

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

  // Reject either a wrong output shape or an unsupported activation at CheckSpecs.
  void ExpectRejected(InvalidCase invalid) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    const int activation =
      invalid == kActivation ? static_cast<int>(schema::ActivationType_UNKNOWN) : schema::ActivationType_NO_ACTIVATION;
    auto *param = CreateAffineParam(activation);
    ASSERT_NE(param, nullptr);
    if (invalid == kNonConsecutiveContext) {
      // Introduce a jump that keeps the first/last span but breaks strict consecutiveness.
      auto *affine = reinterpret_cast<AffineParameter *>(param);
      affine->context_[1] = kContext[1] + 1;
    }

    const TypeId weight_dtype = invalid == kWeightDtype ? kNumberTypeFloat16 : kNumberTypeFloat32;
    auto *input0 = new lite::Tensor(kNumberTypeFloat32, {1, kA, kB}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *input1 = new lite::Tensor(weight_dtype, {1, kDim, kO}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    std::vector<int> bias_shape = {1, kRows, kO};
    if (invalid == kBiasShape) {
      bias_shape[kColDimIdx] = kO + 1;
    }
    auto *bias = new lite::Tensor(kNumberTypeFloat32, bias_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    std::vector<int> out_shape = {1, kRows, kO};
    if (invalid == kOutputShape) {
      out_shape[kColDimIdx] = kO + 1;
    }
    auto *output = new lite::Tensor(kNumberTypeFloat32, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    for (auto *t : {input0, input1, bias, output}) {
      ASSERT_EQ(lite::RET_OK, t->MallocData(allocator_));
    }
    inputs = {input0, input1, bias};
    outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Affine};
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

TEST_F(TestDSP_Affine, Affine_OutputShapeMismatch_FallsBackToCpu) { ExpectRejected(kOutputShape); }
TEST_F(TestDSP_Affine, Affine_UnsupportedActivation_FallsBackToCpu) { ExpectRejected(kActivation); }
TEST_F(TestDSP_Affine, Affine_BiasShapeMismatch_FallsBackToCpu) { ExpectRejected(kBiasShape); }
TEST_F(TestDSP_Affine, Affine_WeightDtypeMismatch_FallsBackToCpu) { ExpectRejected(kWeightDtype); }
TEST_F(TestDSP_Affine, Affine_NonConsecutiveContext_FallsBackToCpu) { ExpectRejected(kNonConsecutiveContext); }
TEST_F(TestDSP_Affine, Affine_Fp32_Increment) { RunAffineIncrementCase(kNumberTypeFloat32); }
TEST_F(TestDSP_Affine, Affine_Fp16_Increment) { RunAffineIncrementCase(kNumberTypeFloat16); }
TEST_F(TestDSP_Affine, Affine_Fp32_NoAct) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_NO_ACTIVATION); }
TEST_F(TestDSP_Affine, Affine_Fp32_Relu) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_RELU); }
TEST_F(TestDSP_Affine, Affine_Fp32_Relu6) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_RELU6); }
TEST_F(TestDSP_Affine, Affine_Fp32_Sigmoid) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_SIGMOID); }
TEST_F(TestDSP_Affine, Affine_Fp32_Tanh) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_TANH); }
TEST_F(TestDSP_Affine, Affine_Fp32_Swish) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_SWISH); }
TEST_F(TestDSP_Affine, Affine_Fp32_Hswish) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_HSWISH); }
TEST_F(TestDSP_Affine, Affine_Fp32_Hsigmoid) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_HSIGMOID); }
TEST_F(TestDSP_Affine, Affine_Fp32_Softplus) { RunAffineCase(kNumberTypeFloat32, schema::ActivationType_SOFTPLUS); }
TEST_F(TestDSP_Affine, Affine_Fp16_NoAct) { RunAffineCase(kNumberTypeFloat16, schema::ActivationType_NO_ACTIVATION); }
TEST_F(TestDSP_Affine, Affine_Fp16_Relu) { RunAffineCase(kNumberTypeFloat16, schema::ActivationType_RELU); }
TEST_F(TestDSP_Affine, Affine_Fp16_Relu6) { RunAffineCase(kNumberTypeFloat16, schema::ActivationType_RELU6); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
