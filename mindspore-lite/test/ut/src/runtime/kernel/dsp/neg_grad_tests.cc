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
#include <functional>
#include <numeric>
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
// A row and a matrix holding the same number of elements, to show the kernel walks geometry and not rank.
constexpr int kRankTwoRows = 16;
constexpr int kRankTwoCols = 16;
constexpr size_t kComplexComponents = 2;
constexpr size_t kRealPart = 0;
constexpr size_t kImagPart = 1;
// The gradients cycle over this many steps, centred on zero, so both signs and an exact zero reach the kernel.
constexpr int kValueCycle = 13;
constexpr int kValueCenter = kValueCycle / 2;
// The imaginary part walks the same cycle in another order, so a kernel that flipped only one of the two parts,
// or read the pair the wrong way round, cannot pass.
constexpr int kImagFactor = 5;

bool IsComplex(TypeId t) { return t == kNumberTypeComplex64; }

// Where a part of an element sits in the buffer: a complex operand is two values wide, a real one a single value.
size_t FlatIndexOf(size_t i, size_t part, TypeId t) { return IsComplex(t) ? i * kComplexComponents + part : i; }

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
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
      ADD_FAILURE() << "neg_grad test: no value was stored for dtype " << static_cast<int>(t) << ".";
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
      ADD_FAILURE() << "neg_grad test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

double RealValueOf(size_t i) { return static_cast<double>(static_cast<int>(i % kValueCycle) - kValueCenter); }

double ImagValueOf(size_t i) {
  return static_cast<double>(static_cast<int>((i * kImagFactor) % kValueCycle) - kValueCenter);
}
}  // namespace

class TestDSP_NegGrad : public DSPCommonTest {
 public:
  // One case: an incoming gradient of the given width, flipped element by element into the gradient of the input.
  void RunNegGradCase(TypeId dtype, const std::vector<int> &shape) {
    InitDSPRuntime();
    const size_t n = ElementsOf(shape);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_NegGrad;

    auto *dy = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    for (size_t i = 0; i < n; ++i) {
      StorePart(dy->MutableData(), i, kRealPart, dtype, RealValueOf(i));
      if (IsComplex(dtype)) {
        StorePart(dy->MutableData(), i, kImagPart, dtype, ImagValueOf(i));
      }
    }
    inputs.push_back(dy);

    auto *dx = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dx->MallocData(allocator_));
    ASSERT_NE(dx->MutableData(), nullptr);
    std::memset(dx->MutableData(), 0, n * lite::DataTypeSize(dtype));
    outputs.push_back(dx);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_NegGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // The gradient of a negation is the incoming gradient with its sign flipped, exact in every width, so the
    // check asks for equality rather than a bound.
    for (size_t i = 0; i < n; ++i) {
      ASSERT_DOUBLE_EQ(LoadPart(dx->MutableData(), i, kRealPart, dtype), -RealValueOf(i))
        << "neg_grad dx differs at element " << i;
      if (IsComplex(dtype)) {
        ASSERT_DOUBLE_EQ(LoadPart(dx->MutableData(), i, kImagPart, dtype), -ImagValueOf(i))
          << "neg_grad dx differs on the imaginary part at element " << i;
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

  // A key the registry holds nothing for: the operator is left to the CPU rather than run wrong on the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_NegGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description the kernel itself turns down.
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
    param->type_ = schema::PrimitiveType_NegGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_NegGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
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
};

TEST_F(TestDSP_NegGrad, Fp32) { RunNegGradCase(kNumberTypeFloat32, {kLength}); }
TEST_F(TestDSP_NegGrad, Fp16) { RunNegGradCase(kNumberTypeFloat16, {kLength}); }
TEST_F(TestDSP_NegGrad, Int16) { RunNegGradCase(kNumberTypeInt16, {kLength}); }
TEST_F(TestDSP_NegGrad, Int32) { RunNegGradCase(kNumberTypeInt32, {kLength}); }
TEST_F(TestDSP_NegGrad, Complex64) { RunNegGradCase(kNumberTypeComplex64, {kLength}); }
// The kernel walks a flat length, so a matrix gives the same answer as the row of the same size.
TEST_F(TestDSP_NegGrad, Fp32RankTwo) { RunNegGradCase(kNumberTypeFloat32, {kRankTwoRows, kRankTwoCols}); }

TEST_F(TestDSP_NegGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_NegGrad, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
TEST_F(TestDSP_NegGrad, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
TEST_F(TestDSP_NegGrad, Complex128IsRejected) { ExpectNoKernel(kNumberTypeComplex128); }
TEST_F(TestDSP_NegGrad, OutputWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {kLength}, {kLength});
}
// The gradient of neg keeps the width of the gradient it was handed, complex included.
TEST_F(TestDSP_NegGrad, OutputIsNotComplexIsRejected) {
  ExpectRejected(kNumberTypeComplex64, kNumberTypeFloat32, {kLength}, {kLength});
}
TEST_F(TestDSP_NegGrad, OutputShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength / 2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
