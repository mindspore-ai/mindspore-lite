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
constexpr int kLength = 32;
constexpr int kHalfLength = kLength / 2;
constexpr int kComplexLength = 8;
constexpr int kValueModulus = 9;
constexpr int kValueCenter = 4;
constexpr int kImagShift = 3;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr float kComplexErrBound = 1e-5f;

// Small integer values keep the squares inside the width of every dtype in the FT04 list.
float InputValue(int index) { return static_cast<float>((index % kValueModulus) - kValueCenter); }
float ImagValue(int index) { return static_cast<float>(((index + kImagShift) % kValueModulus) - kValueCenter); }

void StoreValue(lite::Tensor *tensor, int index, TypeId dtype, float value, float imag) {
  switch (dtype) {
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
      return;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
      return;
    case kNumberTypeComplex64: {
      auto *data = reinterpret_cast<float *>(tensor->MutableData());
      data[index * kComplexComponents] = value;
      data[index * kComplexComponents + kImagOffset] = imag;
      return;
    }
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
      return;
    default:
      ADD_FAILURE() << "Square test does not carry dtype " << static_cast<int>(dtype) << ".";
      return;
  }
}

float LoadValue(const lite::Tensor *tensor, int index, TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat32:
      return reinterpret_cast<const float *>(tensor->data())[index];
    case kNumberTypeInt32:
      return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
    case kNumberTypeInt16:
      return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    case kNumberTypeComplex64:
      return reinterpret_cast<const float *>(tensor->data())[index * kComplexComponents];
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
    default:
      ADD_FAILURE() << "Square test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}
}  // namespace

class TestDSP_Square : public DSPCommonTest {
 public:
  // One pass over the real types: every element is multiplied by itself.
  void RunRealCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Square;

    auto *input = new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int i = 0; i < kLength; ++i) {
      StoreValue(input, i, dtype, InputValue(i), 0.0f);
    }
    auto *output = new lite::Tensor(dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Square};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      const float value = LoadValue(input, i, dtype);
      const float expected = value * value;
      ASSERT_LE(std::fabs(LoadValue(output, i, dtype) - expected), tolerance) << "square differs at element " << i;
    }

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // Complex inputs square both parts: (a + bi)^2 = (a^2 - b^2) + 2ab i.
  void RunComplexCase() {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Square;

    auto *input = new lite::Tensor(kNumberTypeComplex64, {kComplexLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *in_data = reinterpret_cast<float *>(input->MutableData());
    for (int i = 0; i < kComplexLength; ++i) {
      in_data[i * kComplexComponents] = InputValue(i);
      in_data[i * kComplexComponents + kImagOffset] = ImagValue(i);
    }
    auto *output = new lite::Tensor(kNumberTypeComplex64, {kComplexLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeComplex64, NHWC, schema::PrimitiveType_Square};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *out_data = reinterpret_cast<const float *>(output->data());
    for (int i = 0; i < kComplexLength; ++i) {
      const float real = InputValue(i);
      const float imag = ImagValue(i);
      const float expected_real = real * real - imag * imag;
      const float expected_imag = 2.0f * real * imag;
      ASSERT_LE(std::fabs(out_data[i * kComplexComponents] - expected_real), kComplexErrBound)
        << "square real part differs at element " << i;
      ASSERT_LE(std::fabs(out_data[i * kComplexComponents + kImagOffset] - expected_imag), kComplexErrBound)
        << "square imaginary part differs at element " << i;
    }

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the output width and the element count are settled in CheckSpecs.
  void ExpectRejected(TypeId in_dtype, TypeId out_dtype, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Square;

    auto *input = new lite::Tensor(in_dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *output = new lite::Tensor(out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Square};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Square, Fp32) { RunRealCase(kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_Square, Fp16) { RunRealCase(kNumberTypeFloat16, kFp16ErrBound); }
TEST_F(TestDSP_Square, Int16) { RunRealCase(kNumberTypeInt16, 0.0f); }
TEST_F(TestDSP_Square, Int32) { RunRealCase(kNumberTypeInt32, 0.0f); }
TEST_F(TestDSP_Square, Complex64) { RunComplexCase(); }
// The product keeps the input width.
TEST_F(TestDSP_Square, OutputDtypeIsRejected) { ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, {kLength}); }
// Every input element has one square.
TEST_F(TestDSP_Square, OutputShapeIsRejected) { ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kHalfLength}); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
