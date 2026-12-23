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
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/softmax_crossentropy_parameter.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kBatch = 4;
constexpr int kClasses = 5;
// More classes than the workspace slack of the device, so the row span has to follow the class count.
constexpr int kManyClasses = 12;
constexpr int32_t kLabels[kBatch] = {1, 3, 0, 4};
constexpr int32_t kManyLabels[kBatch] = {0, 5, 11, 7};
// The logits differ per row and column, so a transposed row/column read cannot pass.
constexpr int kLogitModulus = 17;
constexpr int kLogitOffset = 8;
constexpr float kLogitStep = 0.25f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;

float LogitValue(int row, int column, int classes) {
  return static_cast<float>((row * classes + column) % kLogitModulus - kLogitOffset) * kLogitStep;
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

// The softmax probabilities of every row, the shape the loss and the gradient are both read from.
std::vector<float> Softmax(int classes) {
  std::vector<float> probs(static_cast<size_t>(kBatch * classes));
  for (int row = 0; row < kBatch; ++row) {
    float max_value = LogitValue(row, 0, classes);
    for (int column = 1; column < classes; ++column) {
      max_value = std::max(max_value, LogitValue(row, column, classes));
    }
    float sum = 0.0f;
    for (int column = 0; column < classes; ++column) {
      const size_t index = static_cast<size_t>(row * classes + column);
      probs[index] = std::exp(LogitValue(row, column, classes) - max_value);
      sum += probs[index];
    }
    for (int column = 0; column < classes; ++column) {
      probs[static_cast<size_t>(row * classes + column)] /= sum;
    }
  }
  return probs;
}
}  // namespace

class TestDSP_SparseSoftmaxCrossEntropyWithLogits : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, bool is_grad, float tolerance) {
    RunCaseWith(kClasses, std::vector<int32_t>(kLabels, kLabels + kBatch), dtype, is_grad, tolerance);
  }

  // One pass over the given class count and labels: the gradient (probabilities minus the one-hot labels,
  // divided by the batch) or the mean loss.
  void RunCaseWith(int classes, const std::vector<int32_t> &labels, TypeId dtype, bool is_grad, float tolerance) {
    InitDSPRuntime();
    const auto probs = Softmax(classes);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SoftmaxCrossEntropyParameter *>(malloc(sizeof(SoftmaxCrossEntropyParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SoftmaxCrossEntropyParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits;
    param->is_grad_ = is_grad;

    auto *logits = new lite::Tensor(dtype, {kBatch, classes}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, logits->MallocData(allocator_));
    for (int row = 0; row < kBatch; ++row) {
      for (int column = 0; column < classes; ++column) {
        StoreValue(logits, row * classes + column, dtype, LogitValue(row, column, classes));
      }
    }
    inputs.push_back(logits);

    auto *labels_tensor = new lite::Tensor(kNumberTypeInt32, {kBatch}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, labels_tensor->MallocData(allocator_));
    std::memcpy(labels_tensor->MutableData(), labels.data(), sizeof(int32_t) * labels.size());
    inputs.push_back(labels_tensor);

    const std::vector<int> out_shape = is_grad ? std::vector<int>{kBatch, classes} : std::vector<int>{1};
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    if (is_grad) {
      for (int row = 0; row < kBatch; ++row) {
        for (int column = 0; column < classes; ++column) {
          const size_t index = static_cast<size_t>(row * classes + column);
          const float expected =
            (probs[index] - (column == labels[static_cast<size_t>(row)] ? 1.0f : 0.0f)) / static_cast<float>(kBatch);
          ASSERT_LE(std::fabs(LoadValue(output, static_cast<int>(index), dtype) - expected), tolerance)
            << "gradient differs at row " << row << " column " << column;
        }
      }
    } else {
      float expected = 0.0f;
      for (int row = 0; row < kBatch; ++row) {
        expected -= std::log(probs[static_cast<size_t>(row * classes + labels[static_cast<size_t>(row)])]);
      }
      expected /= static_cast<float>(kBatch);
      ASSERT_LE(std::fabs(LoadValue(output, 0, dtype) - expected), tolerance) << "mean loss differs";
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // Labels that name no class: the kernel is created and refuses them only when it reads them at run time.
  void ExpectLabelsRejected(const std::vector<int32_t> &labels) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SoftmaxCrossEntropyParameter *>(malloc(sizeof(SoftmaxCrossEntropyParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SoftmaxCrossEntropyParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits;
    param->is_grad_ = true;

    auto *logits = new lite::Tensor(kNumberTypeFloat32, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, logits->MallocData(allocator_));
    for (int row = 0; row < kBatch; ++row) {
      for (int column = 0; column < kClasses; ++column) {
        StoreValue(logits, row * kClasses + column, kNumberTypeFloat32, LogitValue(row, column, kClasses));
      }
    }
    inputs.push_back(logits);

    auto *labels_tensor = new lite::Tensor(kNumberTypeInt32, {kBatch}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, labels_tensor->MallocData(allocator_));
    std::memcpy(labels_tensor->MutableData(), labels.data(), sizeof(int32_t) * labels.size());
    inputs.push_back(labels_tensor);

    auto *output = new lite::Tensor(kNumberTypeFloat32, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                             schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down.
  void ExpectRejected(bool is_grad, TypeId label_dtype, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SoftmaxCrossEntropyParameter *>(malloc(sizeof(SoftmaxCrossEntropyParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SoftmaxCrossEntropyParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits;
    param->is_grad_ = is_grad;

    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, {kBatch, kClasses}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(label_dtype, {kBatch}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                             schema::PrimitiveType_SparseSoftmaxCrossEntropyWithLogits};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete outputs[0];
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, Fp32Grad) { RunCase(kNumberTypeFloat32, true, kFp32ErrBound); }
TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, Fp32Loss) { RunCase(kNumberTypeFloat32, false, kFp32ErrBound); }
TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, Fp16Grad) { RunCase(kNumberTypeFloat16, true, kFp16ErrBound); }
// More classes than the workspace slack: the row span has to follow the class count, not a fixed eight.
TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, ManyClassesGrad) {
  RunCaseWith(kManyClasses, std::vector<int32_t>(kManyLabels, kManyLabels + kBatch), kNumberTypeFloat32, true,
              kFp32ErrBound);
}
// A label has to name a class of its row.
TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, LabelOutOfRangeIsRejected) {
  ExpectLabelsRejected({kLabels[0], kLabels[1], kLabels[2], kClasses});
}
// Labels name a class, so they have to be int32.
TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, LabelDtypeIsRejected) {
  ExpectRejected(true, kNumberTypeFloat32, {kBatch, kClasses});
}
// Without is_grad the output is the scalar mean loss, not the gradient.
TEST_F(TestDSP_SparseSoftmaxCrossEntropyWithLogits, LossShapeIsRejected) {
  ExpectRejected(false, kNumberTypeInt32, {kBatch, kClasses});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
