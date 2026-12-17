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

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kLength = 96;
constexpr int kLogitModulus = 17;
constexpr int kLogitOffset = 8;
constexpr float kLogitStep = 0.5f;
// The incoming gradient is neither 0 nor 1, so dropping the scaling shows up as a value mismatch.
constexpr int kDlossModulus = 3;
constexpr float kDlossBase = 0.5f;
constexpr float kDlossStep = 0.25f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;

float LogitValue(int index) { return static_cast<float>(index % kLogitModulus - kLogitOffset) * kLogitStep; }
float LabelValue(int index) { return (index % 2) ? 1.0f : 0.0f; }
float DlossValue(int index) { return kDlossBase + kDlossStep * static_cast<float>(index % kDlossModulus); }

float Sigmoid(float value) {
  if (value > 0.0f) {
    return 1.0f / (1.0f + std::exp(-value));
  }
  return std::exp(value) / (1.0f + std::exp(value));
}

float ReferenceGrad(float logit, float label, float dloss) { return (Sigmoid(logit) - label) * dloss; }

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
}  // namespace

class TestDSP_SigmoidCrossEntropyWithLogitsGrad : public DSPCommonTest {
 public:
  // One pass: every element carries (sigmoid(logit) - label) * dloss.
  void RunCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad;

    const std::vector<int> shape = {kLength};
    auto *logits = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, logits->MallocData(allocator_));
    auto *labels = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, labels->MallocData(allocator_));
    auto *dloss = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dloss->MallocData(allocator_));
    for (int i = 0; i < kLength; ++i) {
      StoreValue(logits, i, dtype, LogitValue(i));
      StoreValue(labels, i, dtype, LabelValue(i));
      StoreValue(dloss, i, dtype, DlossValue(i));
    }
    inputs.push_back(logits);
    inputs.push_back(labels);
    inputs.push_back(dloss);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      const float expected = ReferenceGrad(LogitValue(i), LabelValue(i), DlossValue(i));
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "gradient differs at element " << i;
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

  // The scratch buffer is reused for a same-sized second run and grown when the shape gets bigger.
  void ResizeCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad;

    const int small_length = kLength / 2;
    auto *logits = new lite::Tensor(dtype, {small_length}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, logits->MallocData(allocator_));
    auto *labels = new lite::Tensor(dtype, {small_length}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, labels->MallocData(allocator_));
    auto *dloss = new lite::Tensor(dtype, {small_length}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dloss->MallocData(allocator_));
    auto *output = new lite::Tensor(dtype, {small_length}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    inputs.push_back(logits);
    inputs.push_back(labels);
    inputs.push_back(dloss);
    outputs.push_back(output);
    FillValues(logits, labels, dloss, dtype, small_length);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    ExpectGrad(output, dtype, small_length, tolerance);

    // Same shape again: the existing scratch buffer is big enough and is reused.
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    ExpectGrad(output, dtype, small_length, tolerance);

    // Bigger shape: the scratch has to be grown and the new values have to come out right.
    for (auto *tensor : inputs) {
      tensor->FreeData();
      tensor->set_shape({kLength});
      ASSERT_EQ(lite::RET_OK, tensor->MallocData(allocator_));
    }
    output->FreeData();
    output->set_shape({kLength});
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    FillValues(logits, labels, dloss, dtype, kLength);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    ExpectGrad(output, dtype, kLength, tolerance);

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

  void FillValues(lite::Tensor *logits, lite::Tensor *labels, lite::Tensor *dloss, TypeId dtype, int length) {
    for (int i = 0; i < length; ++i) {
      StoreValue(logits, i, dtype, LogitValue(i));
      StoreValue(labels, i, dtype, LabelValue(i));
      StoreValue(dloss, i, dtype, DlossValue(i));
    }
  }

  void ExpectGrad(lite::Tensor *output, TypeId dtype, int length, float tolerance) {
    for (int i = 0; i < length; ++i) {
      const float expected = ReferenceGrad(LogitValue(i), LabelValue(i), DlossValue(i));
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "gradient differs at element " << i;
    }
  }

  // A description the kernel turns down: the incoming gradient has to pair up with the logits.
  void ExpectRejected(TypeId dtype, const std::vector<int> &dloss_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad;

    inputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(dtype, dloss_shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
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

TEST_F(TestDSP_SigmoidCrossEntropyWithLogitsGrad, Fp32) { RunCase(kNumberTypeFloat32, kFp32ErrBound); }

TEST_F(TestDSP_SigmoidCrossEntropyWithLogitsGrad, Fp16) { RunCase(kNumberTypeFloat16, kFp16ErrBound); }

// One instance reused for a same-sized run and then for a bigger shape: the scratch is reused and then grown.
TEST_F(TestDSP_SigmoidCrossEntropyWithLogitsGrad, ScratchIsReusedAndGrown) {
  ResizeCase(kNumberTypeFloat32, kFp32ErrBound);
}

// The scaling multiplies element by element, so the incoming gradient cannot be another shape.
TEST_F(TestDSP_SigmoidCrossEntropyWithLogitsGrad, DlossShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kLength / 2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
