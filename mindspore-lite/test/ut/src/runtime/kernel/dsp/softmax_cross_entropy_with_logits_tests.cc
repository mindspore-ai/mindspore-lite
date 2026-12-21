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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kBatch = 4;
constexpr int kClasses = 5;
constexpr int32_t kLabels[kBatch] = {1, 3, 0, 4};
constexpr int kLogitModulus = 17;
constexpr int kLogitOffset = 8;
constexpr float kLogitStep = 0.25f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;

float LogitValue(int row, int column) {
  return static_cast<float>((row * kClasses + column) % kLogitModulus - kLogitOffset) * kLogitStep;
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

// The softmax probabilities of every row; the loss and the gradient are both read from them.
std::vector<float> Softmax() {
  std::vector<float> probs(static_cast<size_t>(kBatch * kClasses));
  for (int row = 0; row < kBatch; ++row) {
    float max_value = LogitValue(row, 0);
    for (int column = 1; column < kClasses; ++column) {
      max_value = std::max(max_value, LogitValue(row, column));
    }
    float sum = 0.0f;
    for (int column = 0; column < kClasses; ++column) {
      const size_t index = static_cast<size_t>(row * kClasses + column);
      probs[index] = std::exp(LogitValue(row, column) - max_value);
      sum += probs[index];
    }
    for (int column = 0; column < kClasses; ++column) {
      probs[static_cast<size_t>(row * kClasses + column)] /= sum;
    }
  }
  return probs;
}
}  // namespace

class TestDSP_SoftmaxCrossEntropyWithLogits : public DSPCommonTest {
 public:
  // One pass: the per-row loss, and the gradient when the graph carries a grads output.
  void RunCase(TypeId dtype, bool need_grads, float tolerance) {
    InitDSPRuntime();
    const auto probs = Softmax();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SoftmaxCrossEntropyWithLogits;

    auto *logits = new lite::Tensor(dtype, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, logits->MallocData(allocator_));
    auto *labels = new lite::Tensor(dtype, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, labels->MallocData(allocator_));
    for (int row = 0; row < kBatch; ++row) {
      for (int column = 0; column < kClasses; ++column) {
        const int index = row * kClasses + column;
        StoreValue(logits, index, dtype, LogitValue(row, column));
        StoreValue(labels, index, dtype, column == kLabels[row] ? 1.0f : 0.0f);
      }
    }
    inputs.push_back(logits);
    inputs.push_back(labels);

    auto *loss = new lite::Tensor(dtype, {kBatch, 1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, loss->MallocData(allocator_));
    outputs.push_back(loss);
    lite::Tensor *grads = nullptr;
    if (need_grads) {
      grads = new lite::Tensor(dtype, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, grads->MallocData(allocator_));
      outputs.push_back(grads);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SoftmaxCrossEntropyWithLogits};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int row = 0; row < kBatch; ++row) {
      float expected_loss = 0.0f;
      for (int column = 0; column < kClasses; ++column) {
        const size_t index = static_cast<size_t>(row * kClasses + column);
        const float label = column == kLabels[row] ? 1.0f : 0.0f;
        expected_loss -= label * std::log(probs[index]);
        if (need_grads) {
          const float expected_grad = probs[index] - label;
          ASSERT_LE(std::fabs(LoadValue(grads, static_cast<int>(index), dtype) - expected_grad), tolerance)
            << "gradient differs at row " << row << " column " << column;
        }
      }
      ASSERT_LE(std::fabs(LoadValue(loss, row, dtype) - expected_loss), tolerance) << "loss differs at row " << row;
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete loss;
    delete grads;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the labels have to have the shape of the logits.
  void ExpectRejected(const std::vector<int> &label_shape, const std::vector<int> &loss_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SoftmaxCrossEntropyWithLogits;

    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, label_shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, loss_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                             schema::PrimitiveType_SoftmaxCrossEntropyWithLogits};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete outputs[0];
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SoftmaxCrossEntropyWithLogits, Fp32WithGrad) { RunCase(kNumberTypeFloat32, true, kFp32ErrBound); }
TEST_F(TestDSP_SoftmaxCrossEntropyWithLogits, Fp32LossOnly) { RunCase(kNumberTypeFloat32, false, kFp32ErrBound); }
TEST_F(TestDSP_SoftmaxCrossEntropyWithLogits, Fp16WithGrad) { RunCase(kNumberTypeFloat16, true, kFp16ErrBound); }
// The labels are one-hot in the logits shape, so another shape names no class per row.
TEST_F(TestDSP_SoftmaxCrossEntropyWithLogits, LabelShapeIsRejected) {
  ExpectRejected({kBatch, kClasses + 1}, {kBatch, 1});
}
// The loss is one value per row.
TEST_F(TestDSP_SoftmaxCrossEntropyWithLogits, LossShapeIsRejected) {
  ExpectRejected({kBatch, kClasses}, {kBatch + 1, 1});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
