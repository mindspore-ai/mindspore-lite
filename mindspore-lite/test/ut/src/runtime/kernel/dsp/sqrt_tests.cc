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
#include <complex>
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
constexpr int kValueModulus = 16;
constexpr int kValueOffset = 1;
constexpr int kImagShift = 3;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
constexpr int kDynamicDim = -1;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr float kComplexErrBound = 1e-3f;

// Positive values keep the real square root inside the domain the device evaluates.
float InputValue(int index) { return static_cast<float>((index % kValueModulus) + kValueOffset); }
float ImagValue(int index) { return 0.5f * InputValue(index + kImagShift); }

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
      ADD_FAILURE() << "Sqrt test does not carry dtype " << static_cast<int>(dtype) << ".";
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
      ADD_FAILURE() << "Sqrt test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}
}  // namespace

class TestDSP_Sqrt : public DSPCommonTest {
 public:
  // One pass over the real types: floating inputs keep their width, integer inputs produce float.
  void RunRealCase(TypeId in_dtype, TypeId out_dtype, float tolerance) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Sqrt;

    auto *input = new lite::Tensor(in_dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int i = 0; i < kLength; ++i) {
      StoreValue(input, i, in_dtype, InputValue(i), 0.0f);
    }
    auto *output = new lite::Tensor(out_dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Sqrt};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      const float expected = std::sqrt(LoadValue(input, i, in_dtype));
      const float got = LoadValue(output, i, out_dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "sqrt differs at element " << i;
    }

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // Complex inputs keep the complex width and take the principal square root.
  void RunComplexCase() {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Sqrt;

    auto *input = new lite::Tensor(kNumberTypeComplex64, {kComplexLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *in_data = reinterpret_cast<float *>(input->MutableData());
    std::vector<std::complex<float>> values(static_cast<size_t>(kComplexLength));
    for (int i = 0; i < kComplexLength; ++i) {
      values[static_cast<size_t>(i)] = std::complex<float>(InputValue(i), ImagValue(i));
      in_data[i * kComplexComponents] = values[static_cast<size_t>(i)].real();
      in_data[i * kComplexComponents + kImagOffset] = values[static_cast<size_t>(i)].imag();
    }
    auto *output = new lite::Tensor(kNumberTypeComplex64, {kComplexLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeComplex64, NHWC, schema::PrimitiveType_Sqrt};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *out_data = reinterpret_cast<const float *>(output->data());
    for (int i = 0; i < kComplexLength; ++i) {
      const auto expected = std::sqrt(values[static_cast<size_t>(i)]);
      ASSERT_LE(std::fabs(out_data[i * kComplexComponents] - expected.real()), kComplexErrBound)
        << "sqrt real part differs at element " << i;
      ASSERT_LE(std::fabs(out_data[i * kComplexComponents + kImagOffset] - expected.imag()), kComplexErrBound)
        << "sqrt imaginary part differs at element " << i;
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
    param->type_ = schema::PrimitiveType_Sqrt;

    auto *input = new lite::Tensor(in_dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *output = new lite::Tensor(out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Sqrt};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // A width the device cannot serve is refused in Prepare even while a shape still carries -1, so the graph
  // falls back to the CPU instead of failing at Run.
  void ExpectDynamicDtypeRejectedAtPrepare(TypeId in_dtype, TypeId out_dtype) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Sqrt;

    auto *input = new lite::Tensor(in_dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *output = new lite::Tensor(out_dtype, {kLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    output->set_shape({kDynamicDim});  // The creator skips CheckSpecs while the output still holds -1.
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Sqrt};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Prepare(), lite::RET_ERROR);

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Sqrt, Fp32) { RunRealCase(kNumberTypeFloat32, kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_Sqrt, Fp16) { RunRealCase(kNumberTypeFloat16, kNumberTypeFloat16, kFp16ErrBound); }
TEST_F(TestDSP_Sqrt, Int16ToFp32) { RunRealCase(kNumberTypeInt16, kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_Sqrt, Int32ToFp32) { RunRealCase(kNumberTypeInt32, kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_Sqrt, Complex64) { RunComplexCase(); }
// Integer inputs make the device write float, so a graph that keeps the integer width falls back to the CPU.
TEST_F(TestDSP_Sqrt, Int16OutputIsRejected) { ExpectRejected(kNumberTypeInt16, kNumberTypeInt16, {kLength}); }
// Floating inputs keep their width too.
TEST_F(TestDSP_Sqrt, Fp32Fp16OutputIsRejected) { ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, {kLength}); }
// The output holds one root per input element.
TEST_F(TestDSP_Sqrt, OutputShapeIsRejected) { ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kHalfLength}); }
// An integer width paired with an integer output is refused in Prepare even while a shape still carries -1.
TEST_F(TestDSP_Sqrt, DynamicShapeDtypeIsRejectedAtPrepare) {
  ExpectDynamicDtypeRejectedAtPrepare(kNumberTypeInt16, kNumberTypeInt16);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
