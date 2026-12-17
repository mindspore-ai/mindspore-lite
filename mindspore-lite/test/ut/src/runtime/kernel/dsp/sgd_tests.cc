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

#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/opencl/common.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/optimizer.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kSgdLength = 1024;
constexpr int kScalarLength = 1;
constexpr float kLearningRate = 0.01f;
constexpr float kMomentum = 0.9f;
constexpr float kDampening = 0.1f;
constexpr float kWeightDecay = 1e-4f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-3f;
constexpr float kFirstStepStat = 1.0f;
constexpr float kDoneStat = 0.0f;
constexpr float kWeightBase = 0.25f;
constexpr float kWeightStep = 0.00035f;
constexpr float kAccumulateBase = 0.01f;
constexpr float kAccumulateStep = 0.0002f;
constexpr int kAccumulateModulus = 97;
constexpr float kGradientScale = 0.2f;
constexpr float kGradientFrequency = 0.01f;

// Non-uniform data on purpose: constant weights hide operand-order and index bugs.
std::vector<float> BuildWeightData() {
  std::vector<float> data(kSgdLength);
  for (int i = 0; i < kSgdLength; ++i) {
    data[i] = kWeightBase + kWeightStep * static_cast<float>(i);
  }
  return data;
}

std::vector<float> BuildAccumulateData() {
  std::vector<float> data(kSgdLength);
  for (int i = 0; i < kSgdLength; ++i) {
    data[i] = kAccumulateBase + kAccumulateStep * static_cast<float>(i % kAccumulateModulus);
  }
  return data;
}

std::vector<float> BuildGradientData() {
  std::vector<float> data(kSgdLength);
  for (int i = 0; i < kSgdLength; ++i) {
    data[i] = kGradientScale * std::sin(kGradientFrequency * static_cast<float>(i));
  }
  return data;
}

// Mirrors DoSgd in src/litert/kernel/cpu/fp32_grad/sgd.cc.
void SgdStepReference(std::vector<float> *weight, std::vector<float> *accumulate, std::vector<float> *gradient,
                      float lr, float dampening, float moment, float weight_decay, bool nesterov) {
  for (int i = 0; i < kSgdLength; ++i) {
    if (weight_decay > 0.0f) {
      (*gradient)[i] += (*weight)[i] * weight_decay;
    }
    if (moment > 0.0f) {
      const float accu = (*accumulate)[i] * moment + (*gradient)[i] * (1.0f - dampening);
      (*accumulate)[i] = accu;
      (*weight)[i] -= (nesterov ? (accu * moment + (*gradient)[i]) : accu) * lr;
    } else {
      (*weight)[i] -= (*gradient)[i] * lr;
    }
  }
}

// Mirrors DoSgdInit: the first step seeds accumulate from the post-decay gradient and keeps no
// momentum history.
void SgdFirstStepReference(std::vector<float> *weight, std::vector<float> *accumulate,
                           const std::vector<float> &gradient, float lr, float moment, float weight_decay,
                           bool nesterov) {
  for (int i = 0; i < kSgdLength; ++i) {
    float grad = gradient[i];
    if (weight_decay > 0.0f) {
      grad += (*weight)[i] * weight_decay;
    }
    (*accumulate)[i] = grad;
    (*weight)[i] -= (nesterov ? (grad * moment + grad) : grad) * lr;
  }
}

void FillTensorsFp32(lite::Tensor *weight, lite::Tensor *accumulate, lite::Tensor *gradient,
                     const std::vector<float> &weight_data, const std::vector<float> &accumulate_data,
                     const std::vector<float> &gradient_data) {
  std::copy(weight_data.begin(), weight_data.end(), reinterpret_cast<float *>(weight->MutableData()));
  std::copy(accumulate_data.begin(), accumulate_data.end(), reinterpret_cast<float *>(accumulate->MutableData()));
  std::copy(gradient_data.begin(), gradient_data.end(), reinterpret_cast<float *>(gradient->MutableData()));
}

void FillTensorsFp16(lite::Tensor *weight, lite::Tensor *accumulate, lite::Tensor *gradient,
                     const std::vector<float> &weight_data, const std::vector<float> &accumulate_data,
                     const std::vector<float> &gradient_data) {
  auto *weight_half = reinterpret_cast<uint16_t *>(weight->MutableData());
  auto *accumulate_half = reinterpret_cast<uint16_t *>(accumulate->MutableData());
  auto *gradient_half = reinterpret_cast<uint16_t *>(gradient->MutableData());
  for (int i = 0; i < kSgdLength; ++i) {
    weight_half[i] = Fp32ToFp16(weight_data[i]);
    accumulate_half[i] = Fp32ToFp16(accumulate_data[i]);
    gradient_half[i] = Fp32ToFp16(gradient_data[i]);
  }
}

void FillScalar(lite::Tensor *tensor, float value) { reinterpret_cast<float *>(tensor->MutableData())[0] = value; }

std::vector<float> ToFp32(const uint16_t *half, int length) {
  std::vector<float> data(length);
  for (int i = 0; i < length; ++i) {
    data[i] = Fp16ToFp32(half[i]);
  }
  return data;
}

std::vector<float> RoundToFp16(const std::vector<float> &data) {
  std::vector<float> rounded(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    rounded[i] = Fp16ToFp32(Fp32ToFp16(data[i]));
  }
  return rounded;
}
}  // namespace

class TestDSP_SGD : public DSPCommonTest {};

TEST_F(TestDSP_SGD, Sgd_Fp32_NoMomentum) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);
  auto *stat = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(stat->MallocData(allocator_), lite::RET_OK);

  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  inputs.push_back(stat);
  outputs.push_back(weight);

  auto weight_data = BuildWeightData();
  auto accumulate_data = BuildAccumulateData();
  auto gradient_data = BuildGradientData();
  FillTensorsFp32(weight, accumulate, gradient, weight_data, accumulate_data, gradient_data);
  FillScalar(lr, kLearningRate);
  FillScalar(moment, 0.0f);
  FillScalar(stat, kDoneStat);

  auto expected_weight = weight_data;
  auto expected_accumulate = accumulate_data;
  auto expected_gradient = gradient_data;
  SgdStepReference(&expected_weight, &expected_accumulate, &expected_gradient, kLearningRate, 0.0f, 0.0f, 0.0f, false);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);
  param->dampening_ = 0.0f;
  param->use_nesterov_ = false;
  param->weight_decay_ = 0.0f;

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(weight->MutableData()), expected_weight.data(), kSgdLength,
                                 kFp32ErrBound));

  delete kernel;
  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  delete stat;
  UninitDSPRuntime();
}

TEST_F(TestDSP_SGD, Sgd_Fp32_Momentum) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);
  auto *stat = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(stat->MallocData(allocator_), lite::RET_OK);

  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  inputs.push_back(stat);
  outputs.push_back(weight);

  auto weight_data = BuildWeightData();
  auto accumulate_data = BuildAccumulateData();
  auto gradient_data = BuildGradientData();
  FillTensorsFp32(weight, accumulate, gradient, weight_data, accumulate_data, gradient_data);
  FillScalar(lr, kLearningRate);
  FillScalar(moment, kMomentum);
  FillScalar(stat, kDoneStat);

  auto expected_weight = weight_data;
  auto expected_accumulate = accumulate_data;
  auto expected_gradient = gradient_data;
  SgdStepReference(&expected_weight, &expected_accumulate, &expected_gradient, kLearningRate, kDampening, kMomentum,
                   kWeightDecay, false);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);
  param->dampening_ = kDampening;
  param->use_nesterov_ = false;
  param->weight_decay_ = kWeightDecay;

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(weight->MutableData()), expected_weight.data(), kSgdLength,
                                 kFp32ErrBound));
  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(accumulate->MutableData()), expected_accumulate.data(),
                                 kSgdLength, kFp32ErrBound));
  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(gradient->MutableData()), expected_gradient.data(),
                                 kSgdLength, kFp32ErrBound));

  delete kernel;
  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  delete stat;
  UninitDSPRuntime();
}

TEST_F(TestDSP_SGD, Sgd_Fp16_Momentum) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat16, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat16, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat16, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);
  auto *stat = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(stat->MallocData(allocator_), lite::RET_OK);

  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  inputs.push_back(stat);
  outputs.push_back(weight);

  auto weight_data = BuildWeightData();
  auto accumulate_data = BuildAccumulateData();
  auto gradient_data = BuildGradientData();
  FillTensorsFp16(weight, accumulate, gradient, weight_data, accumulate_data, gradient_data);
  FillScalar(lr, kLearningRate);
  FillScalar(moment, kMomentum);
  FillScalar(stat, kDoneStat);

  // The fp16 kernel rounds every stored value to fp16, so the reference starts from the quantized
  // inputs and is quantized again before comparing.
  auto expected_weight = RoundToFp16(weight_data);
  auto expected_accumulate = RoundToFp16(accumulate_data);
  auto expected_gradient = RoundToFp16(gradient_data);
  SgdStepReference(&expected_weight, &expected_accumulate, &expected_gradient, kLearningRate, 0.0f, kMomentum, 0.0f,
                   true);
  expected_weight = RoundToFp16(expected_weight);
  expected_accumulate = RoundToFp16(expected_accumulate);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);
  param->dampening_ = 0.0f;
  param->use_nesterov_ = true;
  param->weight_decay_ = 0.0f;

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat16, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  auto weight_after = ToFp32(reinterpret_cast<uint16_t *>(weight->MutableData()), kSgdLength);
  auto accumulate_after = ToFp32(reinterpret_cast<uint16_t *>(accumulate->MutableData()), kSgdLength);
  EXPECT_EQ(0, CompareOutputData(weight_after.data(), expected_weight.data(), kSgdLength, kFp16ErrBound));
  EXPECT_EQ(0, CompareOutputData(accumulate_after.data(), expected_accumulate.data(), kSgdLength, kFp16ErrBound));

  delete kernel;
  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  delete stat;
  UninitDSPRuntime();
}

TEST_F(TestDSP_SGD, Sgd_Fp32_FirstStep) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);
  auto *stat = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(stat->MallocData(allocator_), lite::RET_OK);

  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  inputs.push_back(stat);
  outputs.push_back(weight);

  auto weight_data = BuildWeightData();
  auto accumulate_data = BuildAccumulateData();
  auto gradient_data = BuildGradientData();
  FillTensorsFp32(weight, accumulate, gradient, weight_data, accumulate_data, gradient_data);
  FillScalar(lr, kLearningRate);
  FillScalar(moment, kMomentum);
  FillScalar(stat, kFirstStepStat);

  auto expected_weight = weight_data;
  auto expected_accumulate = accumulate_data;
  SgdFirstStepReference(&expected_weight, &expected_accumulate, gradient_data, kLearningRate, kMomentum, kWeightDecay,
                        true);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);
  param->dampening_ = 0.0f;
  param->use_nesterov_ = true;
  param->weight_decay_ = kWeightDecay;

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(weight->MutableData()), expected_weight.data(), kSgdLength,
                                 kFp32ErrBound));
  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(accumulate->MutableData()), expected_accumulate.data(),
                                 kSgdLength, kFp32ErrBound));
  // The first step must flip stat to zero, otherwise every later step would redo the init path.
  EXPECT_FLOAT_EQ(kDoneStat, reinterpret_cast<float *>(stat->MutableData())[0]);

  delete kernel;
  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  delete stat;
  UninitDSPRuntime();
}

TEST_F(TestDSP_SGD, Sgd_Fp32_FirstStepWithoutMomentum) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);
  auto *stat = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(stat->MallocData(allocator_), lite::RET_OK);

  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  inputs.push_back(stat);
  outputs.push_back(weight);

  auto weight_data = BuildWeightData();
  auto accumulate_data = BuildAccumulateData();
  auto gradient_data = BuildGradientData();
  FillTensorsFp32(weight, accumulate, gradient, weight_data, accumulate_data, gradient_data);
  FillScalar(lr, kLearningRate);
  FillScalar(moment, 0.0f);
  FillScalar(stat, kFirstStepStat);

  // Without momentum the device leaves accumulate alone, so this is the case that proves the first step re-seeds it
  // from the weight-decayed gradient instead of leaving the cleared buffer behind.
  auto expected_weight = weight_data;
  auto expected_accumulate = accumulate_data;
  SgdFirstStepReference(&expected_weight, &expected_accumulate, gradient_data, kLearningRate, 0.0f, kWeightDecay,
                        false);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);
  param->dampening_ = 0.0f;
  param->use_nesterov_ = false;
  param->weight_decay_ = kWeightDecay;

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(weight->MutableData()), expected_weight.data(), kSgdLength,
                                 kFp32ErrBound));
  EXPECT_EQ(0, CompareOutputData(reinterpret_cast<float *>(accumulate->MutableData()), expected_accumulate.data(),
                                 kSgdLength, kFp32ErrBound));
  EXPECT_FLOAT_EQ(kDoneStat, reinterpret_cast<float *>(stat->MutableData())[0]);

  delete kernel;
  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  delete stat;
  UninitDSPRuntime();
}

TEST_F(TestDSP_SGD, Sgd_InvalidInputCount) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);

  // The stat tensor is deliberately missing.
  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  outputs.push_back(weight);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  // CheckSpecs rejects the graph and the creator frees both kernel and parameter, so the scheduler
  // falls back to the CPU kernel instead of running a stale one.
  EXPECT_EQ(nullptr, kernel);

  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  UninitDSPRuntime();
}

TEST_F(TestDSP_SGD, Sgd_NesterovWithDampening) {
  InitDSPRuntime();
  const std::vector<int> param_shape = {kSgdLength};
  const std::vector<int> scalar_shape = {kScalarLength};

  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  auto *weight = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(weight->MallocData(allocator_), lite::RET_OK);
  auto *accumulate = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::VAR);
  ASSERT_EQ(accumulate->MallocData(allocator_), lite::RET_OK);
  auto *gradient = new lite::Tensor(kNumberTypeFloat32, param_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(gradient->MallocData(allocator_), lite::RET_OK);
  auto *lr = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lr->MallocData(allocator_), lite::RET_OK);
  auto *moment = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(moment->MallocData(allocator_), lite::RET_OK);
  auto *stat = new lite::Tensor(kNumberTypeFloat32, scalar_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(stat->MallocData(allocator_), lite::RET_OK);

  inputs.push_back(weight);
  inputs.push_back(gradient);
  inputs.push_back(lr);
  inputs.push_back(accumulate);
  inputs.push_back(moment);
  inputs.push_back(stat);
  outputs.push_back(weight);

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = opencl::test::CreateParameter<SgdParameter>(schema::PrimitiveType_SGD);
  ASSERT_NE(param, nullptr);
  param->dampening_ = kDampening;
  param->use_nesterov_ = true;

  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SGD};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(nullptr, kernel);

  delete ctx;
  delete weight;
  delete accumulate;
  delete gradient;
  delete lr;
  delete moment;
  delete stat;
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test
#endif  // SUPPORT_FT04
