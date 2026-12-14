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
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/smooth_l1_loss.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kLength = 100;
// The target sits on both sides of the prediction, so both signs of the difference and both branches of the loss
// are taken.
constexpr int kValueModulus = 19;
constexpr int kValueOffset = 9;
constexpr float kValueStep = 0.35f;
constexpr float kTargetShift = 0.6f;
constexpr float kTargetJitter = 0.1f;
constexpr int kTargetJitterModulus = 3;
constexpr float kBeta = 0.5f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 2e-2f;

float PredictValue(int index) { return static_cast<float>(index % kValueModulus - kValueOffset) * kValueStep; }
float TargetValue(int index) {
  const float shift = (index % 2 == 0) ? kTargetShift : -kTargetShift;
  return PredictValue(index) - shift + kTargetJitter * static_cast<float>(index % kTargetJitterModulus);
}

float ReferenceLoss(float predict, float target, float beta) {
  const float diff = std::fabs(predict - target);
  if (diff < beta) {
    return 0.5f * diff * diff / beta;
  }
  return diff - 0.5f * beta;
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

class TestDSP_SmoothL1Loss : public DSPCommonTest {
 public:
  // One pass: the loss of every element against the shared beta.
  void RunCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SmoothL1LossParameter *>(malloc(sizeof(SmoothL1LossParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SmoothL1LossParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SmoothL1Loss;
    param->beta_ = kBeta;

    const std::vector<int> shape = {kLength};
    auto *predict = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, predict->MallocData(allocator_));
    auto *target = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, target->MallocData(allocator_));
    for (int i = 0; i < kLength; ++i) {
      StoreValue(predict, i, dtype, PredictValue(i));
      StoreValue(target, i, dtype, TargetValue(i));
    }
    inputs.push_back(predict);
    inputs.push_back(target);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SmoothL1Loss};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      const float expected = ReferenceLoss(PredictValue(i), TargetValue(i), kBeta);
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

  // A description the kernel turns down: the target cannot be another shape than the prediction.
  void ExpectRejected(TypeId dtype, const std::vector<int> &target_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SmoothL1LossParameter *>(malloc(sizeof(SmoothL1LossParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SmoothL1LossParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SmoothL1Loss;
    param->beta_ = kBeta;

    inputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(dtype, target_shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SmoothL1Loss};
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

TEST_F(TestDSP_SmoothL1Loss, Fp32) { RunCase(kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_SmoothL1Loss, Fp16) { RunCase(kNumberTypeFloat16, kFp16ErrBound); }
// The loss pairs the two operands elementwise, so the target cannot be another shape.
TEST_F(TestDSP_SmoothL1Loss, TargetShapeIsRejected) { ExpectRejected(kNumberTypeFloat32, {kLength / 2}); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
