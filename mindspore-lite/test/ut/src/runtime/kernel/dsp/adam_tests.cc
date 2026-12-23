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
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/optimizer.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kAdamLength = 16;
constexpr int kScalarShape = 1;
constexpr int kBadScalarShape = 2;
constexpr int kOutputCountRejected = 2;
constexpr int kMismatchedLength = kAdamLength - 1;
constexpr float kBeta1 = 0.9f;
constexpr float kBeta2 = 0.999f;
constexpr float kBeta1Power = 0.9f;
constexpr float kBeta2Power = 0.999f;
constexpr float kEpsilon = 1e-8f;
constexpr float kLearningRate = 0.01f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr float kPowerLimit = 1.0f;
constexpr float kPowerAboveLimit = 1.001f;
constexpr float kWeightBase = 1.0f;
constexpr float kWeightStep = 0.25f;
constexpr float kMoment1Base = 0.01f;
constexpr float kMoment1Step = 0.002f;
constexpr float kMoment2Base = 0.03f;
constexpr float kMoment2Step = 0.004f;
constexpr float kGradientBase = 0.05f;
constexpr float kGradientStep = 0.01f;

std::vector<float> BuildRamp(float base, float step) {
  std::vector<float> values(kAdamLength);
  for (int i = 0; i < kAdamLength; ++i) {
    values[static_cast<size_t>(i)] = base + step * static_cast<float>(i);
  }
  return values;
}

std::vector<float> RoundToFp16(const std::vector<float> &values) {
  std::vector<float> rounded(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    rounded[i] = Fp16ToFp32(Fp32ToFp16(values[i]));
  }
  return rounded;
}

void FillValues(lite::Tensor *tensor, const std::vector<float> &values) {
  if (tensor->data_type() == kNumberTypeFloat16) {
    auto *data = reinterpret_cast<uint16_t *>(tensor->MutableData());
    for (size_t i = 0; i < values.size(); ++i) {
      data[i] = Fp32ToFp16(values[i]);
    }
    return;
  }
  auto *data = reinterpret_cast<float *>(tensor->MutableData());
  for (size_t i = 0; i < values.size(); ++i) {
    data[i] = values[i];
  }
}

std::vector<float> ReadValues(const lite::Tensor *tensor) {
  const size_t count = static_cast<size_t>(tensor->ElementsNum());
  std::vector<float> values(count);
  if (tensor->data_type() == kNumberTypeFloat16) {
    const auto *data = reinterpret_cast<const uint16_t *>(tensor->data());
    for (size_t i = 0; i < count; ++i) {
      values[i] = Fp16ToFp32(data[i]);
    }
    return values;
  }
  const auto *data = reinterpret_cast<const float *>(tensor->data());
  for (size_t i = 0; i < count; ++i) {
    values[i] = data[i];
  }
  return values;
}

void AdamReference(const std::vector<float> &moment1_in, const std::vector<float> &moment2_in,
                   const std::vector<float> &gradient, const std::vector<float> &weight_in, bool nesterov,
                   std::vector<float> *weight, std::vector<float> *moment1, std::vector<float> *moment2) {
  *weight = weight_in;
  *moment1 = moment1_in;
  *moment2 = moment2_in;
  const float update_lr = kLearningRate * std::sqrt(1.0f - kBeta2Power) / (1.0f - kBeta1Power);
  const float one_minus_beta1 = 1.0f - kBeta1;
  const float one_minus_beta2 = 1.0f - kBeta2;
  for (size_t i = 0; i < weight->size(); ++i) {
    (*moment1)[i] += (gradient[i] - (*moment1)[i]) * one_minus_beta1;
    (*moment2)[i] += (gradient[i] * gradient[i] - (*moment2)[i]) * one_minus_beta2;
    if (nesterov) {
      (*weight)[i] -=
        update_lr * ((*moment1)[i] * kBeta1 + one_minus_beta1 * gradient[i]) / (std::sqrt((*moment2)[i]) + kEpsilon);
    } else {
      (*weight)[i] -= update_lr * (*moment1)[i] / (std::sqrt((*moment2)[i]) + kEpsilon);
    }
  }
}
}  // namespace

class TestDSP_Adam : public DSPCommonTest {
 public:
  lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape, lite::Category category) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, category);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    return tensor;
  }

  void FillScalar(lite::Tensor *tensor, float value) { reinterpret_cast<float *>(tensor->MutableData())[0] = value; }

  OpParameter *CreateParam(bool nesterov) {
    auto *param = reinterpret_cast<AdamParameter *>(malloc(sizeof(AdamParameter)));
    if (param == nullptr) {
      return nullptr;
    }
    (void)memset(param, 0, sizeof(AdamParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Adam;
    param->op_parameter_.thread_num_ = 1;
    param->use_nesterov_ = nesterov;
    return reinterpret_cast<OpParameter *>(param);
  }

  void RunCase(TypeId dtype, bool nesterov, float tolerance, float beta1_power_value = kBeta1Power,
               float beta2_power_value = kBeta2Power, bool expect_run_failure = false) {
    InitDSPRuntime();
    auto weight_data = BuildRamp(kWeightBase, kWeightStep);
    auto moment1_data = BuildRamp(kMoment1Base, kMoment1Step);
    auto moment2_data = BuildRamp(kMoment2Base, kMoment2Step);
    auto gradient_data = BuildRamp(kGradientBase, kGradientStep);
    if (dtype == kNumberTypeFloat16) {
      weight_data = RoundToFp16(weight_data);
      moment1_data = RoundToFp16(moment1_data);
      moment2_data = RoundToFp16(moment2_data);
      gradient_data = RoundToFp16(gradient_data);
    }

    auto *weight = MakeTensor(dtype, {kAdamLength}, lite::Category::VAR);
    auto *moment1 = MakeTensor(dtype, {kAdamLength}, lite::Category::VAR);
    auto *moment2 = MakeTensor(dtype, {kAdamLength}, lite::Category::VAR);
    auto *gradient = MakeTensor(dtype, {kAdamLength}, lite::Category::CONST_TENSOR);
    auto *beta1_power = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *beta2_power = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *learning_rate = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *beta1 = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *beta2 = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *epsilon = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    for (auto *tensor :
         {weight, moment1, moment2, gradient, beta1_power, beta2_power, learning_rate, beta1, beta2, epsilon}) {
      ASSERT_NE(tensor, nullptr);
    }
    FillValues(weight, weight_data);
    FillValues(moment1, moment1_data);
    FillValues(moment2, moment2_data);
    FillValues(gradient, gradient_data);
    FillScalar(beta1_power, beta1_power_value);
    FillScalar(beta2_power, beta2_power_value);
    FillScalar(learning_rate, kLearningRate);
    FillScalar(beta1, kBeta1);
    FillScalar(beta2, kBeta2);
    FillScalar(epsilon, kEpsilon);

    std::vector<lite::Tensor *> inputs = {weight,        moment1, moment2, beta1_power, beta2_power,
                                          learning_rate, beta1,   beta2,   epsilon,     gradient};
    std::vector<lite::Tensor *> outputs = {weight};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(nesterov);
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Adam};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    if (expect_run_failure) {
      EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
      delete kernel;
      delete ctx;
      for (auto *tensor : inputs) {
        delete tensor;
      }
      UninitDSPRuntime();
      return;
    }
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    std::vector<float> expected_weight;
    std::vector<float> expected_moment1;
    std::vector<float> expected_moment2;
    AdamReference(moment1_data, moment2_data, gradient_data, weight_data, nesterov, &expected_weight, &expected_moment1,
                  &expected_moment2);
    if (dtype == kNumberTypeFloat16) {
      expected_weight = RoundToFp16(expected_weight);
      expected_moment1 = RoundToFp16(expected_moment1);
      expected_moment2 = RoundToFp16(expected_moment2);
    }
    const auto actual_weight = ReadValues(weight);
    const auto actual_moment1 = ReadValues(moment1);
    const auto actual_moment2 = ReadValues(moment2);
    for (size_t i = 0; i < actual_weight.size(); ++i) {
      ASSERT_LE(std::fabs(actual_weight[i] - expected_weight[i]), tolerance) << "Adam weight differs at element " << i;
      ASSERT_LE(std::fabs(actual_moment1[i] - expected_moment1[i]), tolerance)
        << "Adam first moment differs at element " << i;
      ASSERT_LE(std::fabs(actual_moment2[i] - expected_moment2[i]), tolerance)
        << "Adam second moment differs at element " << i;
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  struct RejectSpec {
    TypeId output_dtype = kNumberTypeFloat32;
    TypeId moment_dtype = kNumberTypeFloat32;
    TypeId scalar_dtype = kNumberTypeFloat32;
    int scalar_elements = kScalarShape;
    bool moment_shape_mismatch = false;
    int output_count = 1;
  };

  void ExpectRejected(const RejectSpec &spec) {
    InitDSPRuntime();
    auto *weight = MakeTensor(kNumberTypeFloat32, {kAdamLength}, lite::Category::VAR);
    auto *moment1 = MakeTensor(spec.moment_dtype, {spec.moment_shape_mismatch ? kMismatchedLength : kAdamLength},
                               lite::Category::VAR);
    auto *moment2 = MakeTensor(spec.moment_dtype, {kAdamLength}, lite::Category::VAR);
    auto *gradient = MakeTensor(kNumberTypeFloat32, {kAdamLength}, lite::Category::CONST_TENSOR);
    auto *beta1_power = MakeTensor(spec.scalar_dtype, {spec.scalar_elements}, lite::Category::CONST_TENSOR);
    auto *beta2_power = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *learning_rate = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *beta1 = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *beta2 = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    auto *epsilon = MakeTensor(kNumberTypeFloat32, {kScalarShape}, lite::Category::CONST_TENSOR);
    std::vector<lite::Tensor *> inputs = {weight,        moment1, moment2, beta1_power, beta2_power,
                                          learning_rate, beta1,   beta2,   epsilon,     gradient};
    for (auto *tensor : inputs) {
      ASSERT_NE(tensor, nullptr);
    }
    std::vector<lite::Tensor *> owned = inputs;
    std::vector<lite::Tensor *> outputs;
    for (int i = 0; i < spec.output_count; ++i) {
      auto *output = MakeTensor(spec.output_dtype, {kAdamLength}, lite::Category::CONST_TENSOR);
      ASSERT_NE(output, nullptr);
      outputs.push_back(output);
      owned.push_back(output);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(false);
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Adam};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;
    delete ctx;
    for (auto *tensor : owned) {
      delete tensor;
    }
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Adam, Adam_Fp32) { RunCase(kNumberTypeFloat32, false, kFp32ErrBound); }
TEST_F(TestDSP_Adam, Adam_Fp16) { RunCase(kNumberTypeFloat16, false, kFp16ErrBound); }
TEST_F(TestDSP_Adam, Adam_Fp32Nesterov) { RunCase(kNumberTypeFloat32, true, kFp32ErrBound); }
// The output keeps the weight width; a graph that asks for another width stays on the CPU.
TEST_F(TestDSP_Adam, OutputDtypeIsRejected) {
  RejectSpec spec;
  spec.output_dtype = kNumberTypeFloat16;
  ExpectRejected(spec);
}
// Moments and gradient share the weight width.
TEST_F(TestDSP_Adam, MomentDtypeIsRejected) {
  RejectSpec spec;
  spec.moment_dtype = kNumberTypeFloat16;
  ExpectRejected(spec);
}
// Moments and gradient share the weight shape.
TEST_F(TestDSP_Adam, MomentShapeIsRejected) {
  RejectSpec spec;
  spec.moment_shape_mismatch = true;
  ExpectRejected(spec);
}
// Scalar hyper-parameters are float32 scalars.
TEST_F(TestDSP_Adam, ScalarDtypeIsRejected) {
  RejectSpec spec;
  spec.scalar_dtype = kNumberTypeInt32;
  ExpectRejected(spec);
}
TEST_F(TestDSP_Adam, ScalarShapeIsRejected) {
  RejectSpec spec;
  spec.scalar_elements = kBadScalarShape;
  ExpectRejected(spec);
}
TEST_F(TestDSP_Adam, OutputCountIsRejected) {
  RejectSpec spec;
  spec.output_count = kOutputCountRejected;
  ExpectRejected(spec);
}
// beta1_power must stay below one.
TEST_F(TestDSP_Adam, Beta1PowerAtLimitIsRejected) {
  RunCase(kNumberTypeFloat32, false, kFp32ErrBound, kPowerLimit, kBeta2Power, true);
}
// beta2_power may equal one, but a value above one is rejected.
TEST_F(TestDSP_Adam, Beta2PowerAboveLimitIsRejected) {
  RunCase(kNumberTypeFloat32, false, kFp32ErrBound, kBeta1Power, kPowerAboveLimit, true);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
