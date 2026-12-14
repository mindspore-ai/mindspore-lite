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
constexpr int kSinLength = 100;
constexpr int kValueCenter = kSinLength / 2;
constexpr float kFp32ErrBound = 1e-3f;
constexpr float kFp16ErrBound = 1e-2f;
// The angle sweeps a full turn in quarter steps so the sign changes are exercised.
constexpr int kAngleModulus = 16;
constexpr float kAngleStep = 0.4f;
constexpr int kAngleOffset = 8;

float AngleValue(int index) { return static_cast<float>(index % kAngleModulus - kAngleOffset) * kAngleStep; }
}  // namespace

class TestDSP_Sin : public DSPCommonTest {
 public:
  // Floating point input and output of the same width.
  void RunFloatCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Sin;

    const std::vector<int> shape = {kSinLength};
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int i = 0; i < kSinLength; ++i) {
      if (dtype == kNumberTypeFloat32) {
        reinterpret_cast<float *>(input->MutableData())[i] = AngleValue(i);
      } else {
        reinterpret_cast<uint16_t *>(input->MutableData())[i] = Fp32ToFp16(AngleValue(i));
      }
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Sin};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kSinLength; ++i) {
      const float expected = std::sin(AngleValue(i));
      const float got = (dtype == kNumberTypeFloat32)
                          ? reinterpret_cast<const float *>(output->data())[i]
                          : Fp16ToFp32(reinterpret_cast<const uint16_t *>(output->data())[i]);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "sin differs at element " << i;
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

  // Integer input: armc writes the sine as fp32, so the output tensor carries floats.
  void RunIntegerCase(TypeId in_dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Sin;

    const std::vector<int> shape = {kSinLength};
    auto *input = new lite::Tensor(in_dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    if (in_dtype == kNumberTypeInt16) {
      auto *data = reinterpret_cast<int16_t *>(input->MutableData());
      for (int i = 0; i < kSinLength; ++i) {
        data[i] = static_cast<int16_t>(i - kValueCenter);
      }
    } else {
      auto *data = reinterpret_cast<int32_t *>(input->MutableData());
      for (int i = 0; i < kSinLength; ++i) {
        data[i] = i - kValueCenter;
      }
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::memset(output->MutableData(), 0, static_cast<size_t>(kSinLength) * sizeof(float));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Sin};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *out_data = reinterpret_cast<const float *>(output->data());
    for (int i = 0; i < kSinLength; ++i) {
      ASSERT_NEAR(out_data[i], std::sin(static_cast<float>(i - kValueCenter)), kFp32ErrBound);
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

  // An integer input paired with an integer output would let the device write floats over integer storage.
  void ExpectRejected(TypeId in_dtype, TypeId out_dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Sin;

    inputs.push_back(new lite::Tensor(in_dtype, {kSinLength}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(out_dtype, {kSinLength}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Sin};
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

TEST_F(TestDSP_Sin, Sin_Fp32) { RunFloatCase(kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_Sin, Sin_Fp16) { RunFloatCase(kNumberTypeFloat16, kFp16ErrBound); }
TEST_F(TestDSP_Sin, Sin_Int16) { RunIntegerCase(kNumberTypeInt16); }
TEST_F(TestDSP_Sin, Sin_Int32) { RunIntegerCase(kNumberTypeInt32); }
// The device writes fp32 for integer input, so an integer output tensor cannot be filled.
TEST_F(TestDSP_Sin, Sin_Int16_IntegerOutputIsRejected) { ExpectRejected(kNumberTypeInt16, kNumberTypeInt16); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
