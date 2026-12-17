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
// Logits spread over both branches of the stable formula, labels both classes.
constexpr int kLogitModulus = 17;
constexpr int kLogitOffset = 8;
constexpr float kLogitStep = 0.5f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;

float LogitValue(int index) { return static_cast<float>(index % kLogitModulus - kLogitOffset) * kLogitStep; }
float LabelValue(int index) { return (index % 2) ? 1.0f : 0.0f; }

// The stable form of -[y*ln(p) + (1-y)*ln(1-p)] with p = sigmoid(x).
float ReferenceLoss(float logit, float label) {
  const float positive = logit > 0.0f ? logit : 0.0f;
  return positive - logit * label + std::log1p(std::exp(-std::fabs(logit)));
}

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

class TestDSP_SigmoidCrossEntropyWithLogits : public DSPCommonTest {
 public:
  // One pass: every element carries the loss of its own logit/label pair.
  void RunCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SigmoidCrossEntropyWithLogits;

    const std::vector<int> shape = {kLength};
    auto *logits = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, logits->MallocData(allocator_));
    auto *labels = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, labels->MallocData(allocator_));
    for (int i = 0; i < kLength; ++i) {
      StoreValue(logits, i, dtype, LogitValue(i));
      StoreValue(labels, i, dtype, LabelValue(i));
    }
    inputs.push_back(logits);
    inputs.push_back(labels);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SigmoidCrossEntropyWithLogits};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      const float expected = ReferenceLoss(LogitValue(i), LabelValue(i));
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "loss differs at element " << i;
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

  // A description the kernel turns down: the label operand cannot be a different shape.
  void ExpectRejected(TypeId dtype, const std::vector<int> &label_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SigmoidCrossEntropyWithLogits;

    inputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(dtype, label_shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SigmoidCrossEntropyWithLogits};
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

TEST_F(TestDSP_SigmoidCrossEntropyWithLogits, Fp32) { RunCase(kNumberTypeFloat32, kFp32ErrBound); }

TEST_F(TestDSP_SigmoidCrossEntropyWithLogits, Fp16) { RunCase(kNumberTypeFloat16, kFp16ErrBound); }

// The loss is written elementwise, so a label vector of another shape cannot be paired up.
TEST_F(TestDSP_SigmoidCrossEntropyWithLogits, LabelShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kLength / 2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
