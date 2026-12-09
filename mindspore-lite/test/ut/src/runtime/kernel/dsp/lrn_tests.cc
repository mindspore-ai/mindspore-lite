/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "src/litert/kernel/cpu/nnacl_c/local_response_norm_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// A picture of channels behind three axes: two samples of three rows of four positions, eight channels last, which is
// the axis the device walks a row of.
constexpr int kSamples = 2;
constexpr int kRows = 3;
constexpr int kColumns = 4;
constexpr int kChannel = 8;
constexpr int kLength = kSamples * kRows * kColumns * kChannel;
// The values change along the channel, so a window taken from the wrong neighbour cannot come out right.
constexpr int kValueCycle = 13;
constexpr int kValueMiddle = 6;
constexpr float kValueStep = 0.25f;
constexpr int kValueStride = 5;
// The window and the three numbers the normalization is defined by.
constexpr int kDepthRadius = 2;
constexpr float kAlpha = 0.25f;
constexpr float kBeta = 0.75f;
constexpr float kBias = 1.0f;
constexpr int kZeroRadius = 0;
constexpr float kNegativeAlpha = -0.25f;
constexpr int kNegativeRadius = -1;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;

float ActivationValue(int64_t index) {
  return static_cast<float>((index * kValueStride) % kValueCycle - kValueMiddle) * kValueStep;
}
}  // namespace

class TestDSP_LRN : public DSPCommonTest {
 public:
  // One normalization: the result of every element is read against the window of its own channel around it.
  void RunNormCase(TypeId dtype, int depth_radius, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<LocalResponseNormParameter *>(malloc(sizeof(LocalResponseNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(LocalResponseNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_LRN;
    param->depth_radius_ = depth_radius;
    param->alpha_ = kAlpha;
    param->beta_ = kBeta;
    param->bias_ = kBias;

    const std::vector<int> shape = {kSamples, kRows, kColumns, kChannel};
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < kLength; ++i) {
      StoreValue(input, i, dtype, ActivationValue(i));
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LRN};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t row = 0; row < kLength / kChannel; ++row) {
      for (int64_t channel = 0; channel < kChannel; ++channel) {
        const int64_t left = std::max<int64_t>(0, channel - depth_radius);
        const int64_t right = std::min<int64_t>(kChannel - 1, channel + depth_radius);
        float squares = 0.0f;
        for (int64_t window = left; window <= right; ++window) {
          const float value = LoadValue(input, row * kChannel + window, dtype);
          squares += value * value;
        }
        const float expected =
          LoadValue(input, row * kChannel + channel, dtype) * std::pow(squares * kAlpha + kBias, -kBeta);
        const float got = LoadValue(output, row * kChannel + channel, dtype);
        ASSERT_LE(std::fabs(got - expected), tolerance) << "lrn differs at row " << row << ", channel " << channel;
      }
    }

    delete kernel;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The tensors are built as the case names them and never filled: the kernel has
  // to refuse them before it reads them.
  void ExpectRejected(TypeId dtype, int depth_radius, float alpha, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<LocalResponseNormParameter *>(malloc(sizeof(LocalResponseNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(LocalResponseNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_LRN;
    param->depth_radius_ = depth_radius;
    param->alpha_ = alpha;
    param->beta_ = kBeta;
    param->bias_ = kBias;

    const std::vector<int> shape = {kSamples, kRows, kColumns, kChannel};
    inputs.push_back(new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LRN};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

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

 private:
  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    if (dtype == kNumberTypeFloat32) {
      return reinterpret_cast<const float *>(tensor->data())[index];
    }
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    }
    reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
  }
};

TEST_F(TestDSP_LRN, Fp32) { RunNormCase(kNumberTypeFloat32, kDepthRadius, kFp32ErrBound); }
TEST_F(TestDSP_LRN, Fp16) { RunNormCase(kNumberTypeFloat16, kDepthRadius, kFp16ErrBound); }
// A window of one channel is the element's own square, which pins where the window starts and ends.
TEST_F(TestDSP_LRN, Fp32ZeroRadius) { RunNormCase(kNumberTypeFloat32, kZeroRadius, kFp32ErrBound); }
// A radius counted backwards is not a window the device can walk.
TEST_F(TestDSP_LRN, NegativeRadiusIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNegativeRadius, kAlpha, {kSamples, kRows, kColumns, kChannel});
}
// The scale of the window cannot be below zero.
TEST_F(TestDSP_LRN, NegativeAlphaIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kDepthRadius, kNegativeAlpha, {kSamples, kRows, kColumns, kChannel});
}
// Normalization keeps the shape, so an output of another shape is not its result.
TEST_F(TestDSP_LRN, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kDepthRadius, kAlpha, {kSamples, kRows, kColumns, kChannel / 2});
}
// The same number of elements, laid out another way: the device fills the buffer in the order of the input, so a
// permuted output would be read back scrambled while every count still agreed.
TEST_F(TestDSP_LRN, PermutedOutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kDepthRadius, kAlpha, {kSamples, kRows, kChannel, kColumns});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
