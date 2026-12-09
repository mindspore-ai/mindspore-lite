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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kLength = 256;
// A row and a matrix holding the same number of elements, to show the kernel walks a flat length.
constexpr int kRankTwoRows = 16;
constexpr int kRankTwoCols = 16;
constexpr size_t kComplexComponents = 2;
constexpr size_t kRealPart = 0;
constexpr size_t kImagPart = 1;
// Powers of two, both signs: their reciprocals are exact in every float width the kernel takes, so the cases can
// ask for equality. Zero never enters the cycle because it has no reciprocal to compare against.
constexpr int kValueCycle = 6;
constexpr int kValueValues[kValueCycle] = {1, 2, 4, -1, -2, -4};
// The imaginary part walks another cycle, so a kernel that read the pair the wrong way round cannot pass.
constexpr int kImagShift = 2;
constexpr double kComplexErrBound = 1e-6;

bool IsComplex(TypeId t) { return t == kNumberTypeComplex64; }

size_t FlatIndexOf(size_t i, size_t part, TypeId t) { return IsComplex(t) ? i * kComplexComponents + part : i; }

size_t ElementsOf(const std::vector<int> &shape) {
  size_t n = 1;
  for (int dim : shape) {
    n *= static_cast<size_t>(dim);
  }
  return n;
}

int RealIntValueOf(size_t i) { return kValueValues[i % kValueCycle]; }

int ImagIntValueOf(size_t i) { return kValueValues[(i + kImagShift) % kValueCycle]; }

double RealValueOf(size_t i) { return static_cast<double>(RealIntValueOf(i)); }

double ImagValueOf(size_t i) { return static_cast<double>(ImagIntValueOf(i)); }

// The reciprocal of a complex operand (a + bi) is (a - bi) / (a^2 + b^2).
double ComplexRealReciprocalOf(size_t i) {
  const double a = RealValueOf(i);
  const double b = ImagValueOf(i);
  return a / (a * a + b * b);
}

double ComplexImagReciprocalOf(size_t i) {
  const double a = RealValueOf(i);
  const double b = ImagValueOf(i);
  return -b / (a * a + b * b);
}

double LoadPart(const void *buf, size_t i, size_t part, TypeId t) {
  const auto at = FlatIndexOf(i, part, t);
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[at]));
    case kNumberTypeFloat32:
    case kNumberTypeComplex64:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[at]);
    case kNumberTypeInt16:
      return static_cast<double>(reinterpret_cast<const int16_t *>(buf)[at]);
    case kNumberTypeInt32:
      return static_cast<double>(reinterpret_cast<const int32_t *>(buf)[at]);
    default:
      ADD_FAILURE() << "reciprocal test: no value was stored for dtype " << static_cast<int>(t) << ".";
      return 0.0;
  }
}

void StorePart(void *buf, size_t i, size_t part, TypeId t, double v) {
  const auto at = FlatIndexOf(i, part, t);
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[at] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
    case kNumberTypeComplex64:
      reinterpret_cast<float *>(buf)[at] = static_cast<float>(v);
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(buf)[at] = static_cast<int16_t>(v);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[at] = static_cast<int32_t>(v);
      break;
    default:
      ADD_FAILURE() << "reciprocal test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}
}  // namespace

class TestDSP_Reciprocal : public DSPCommonTest {
 public:
  void RunReciprocalCase(TypeId dtype, const std::vector<int> &shape) {
    InitDSPRuntime();
    const size_t n = ElementsOf(shape);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Reciprocal;

    auto *input = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (size_t i = 0; i < n; ++i) {
      StorePart(input->MutableData(), i, kRealPart, dtype, RealValueOf(i));
      if (IsComplex(dtype)) {
        StorePart(input->MutableData(), i, kImagPart, dtype, ImagValueOf(i));
      }
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, n * lite::DataTypeSize(dtype));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Reciprocal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < n; ++i) {
      if (IsComplex(dtype)) {
        ASSERT_NEAR(LoadPart(output->data(), i, kRealPart, dtype), ComplexRealReciprocalOf(i), kComplexErrBound)
          << "reciprocal real part differs at element " << i;
        ASSERT_NEAR(LoadPart(output->data(), i, kImagPart, dtype), ComplexImagReciprocalOf(i), kComplexErrBound)
          << "reciprocal imaginary part differs at element " << i;
      } else {
        ASSERT_DOUBLE_EQ(LoadPart(output->data(), i, kRealPart, dtype), 1.0 / RealValueOf(i))
          << "reciprocal differs at element " << i;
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

  // A key the registry holds nothing for, so the operator stays on the CPU instead of running wrong.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Reciprocal};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description the kernel turns down.
  void ExpectRejected(TypeId in_dtype, TypeId out_dtype, const std::vector<int> &in_shape,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(in_dtype, in_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(out_dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Reciprocal;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Reciprocal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    EXPECT_EQ(creator(inputs, outputs, param, ctx, key), nullptr);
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

TEST_F(TestDSP_Reciprocal, Fp32) { RunReciprocalCase(kNumberTypeFloat32, {kLength}); }
TEST_F(TestDSP_Reciprocal, Fp16) { RunReciprocalCase(kNumberTypeFloat16, {kLength}); }
TEST_F(TestDSP_Reciprocal, Complex64) { RunReciprocalCase(kNumberTypeComplex64, {kLength}); }
// The kernel walks a flat length, so a matrix gives the same answer as the row of the same size.
TEST_F(TestDSP_Reciprocal, Fp32RankTwo) { RunReciprocalCase(kNumberTypeFloat32, {kRankTwoRows, kRankTwoCols}); }

// The integer widths are not registered: armc answers them in float (its own cases allocate the output as floats),
// while this operator's result keeps the integer width of its input. They stay on the CPU.
TEST_F(TestDSP_Reciprocal, Int16IsRejected) { ExpectNoKernel(kNumberTypeInt16); }
TEST_F(TestDSP_Reciprocal, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_Reciprocal, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_Reciprocal, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
TEST_F(TestDSP_Reciprocal, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
TEST_F(TestDSP_Reciprocal, Complex128IsRejected) { ExpectNoKernel(kNumberTypeComplex128); }
TEST_F(TestDSP_Reciprocal, OutputWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {kLength}, {kLength});
}
TEST_F(TestDSP_Reciprocal, OutputShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength / 2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
