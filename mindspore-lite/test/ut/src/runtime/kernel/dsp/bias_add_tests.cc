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

#ifdef SUPPORT_FT04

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

namespace mindspore::lite::dsp::test {

namespace {
// A channel count that is neither a power of two nor a divisor of the element index walk, so a device that
// took the channel off another axis or off a mask of the index would show it here rather than pass on an
// aligned shape.
constexpr int kBatch = 2;
constexpr int kRows = 3;
constexpr int kCols = 4;
constexpr int kChannels = 5;
// The walks the two operands are filled along. Both are coprime with kChannels, so every channel meets
// every value of x across the tensor.
constexpr int kValueSpan = 7;
constexpr int kBiasSpan = 11;
constexpr double kImaginaryStep = 0.25;
// The imaginary part of a complex element cycles over this many slots, off by one from the real walk.
constexpr size_t kImaginaryCycle = 3;
// The bounds the armc bias_add test holds the device to for each width. An integer operand has no
// rounding to forgive.
constexpr double kFp32Bound = 1e-5;
constexpr double kFp16Bound = 2e-2;
constexpr double kC64Bound = 1e-4;
// Complex64 keeps its two halves apart in memory, so an element is a pair of floats.
constexpr size_t kComplexComponents = 2;
// The highest rank the kernel carries to the device, mirrored from the kernel file it pins.
constexpr size_t kMaxRank = 8;
// Neither half of any expected value, so an element the device never wrote cannot pass.
constexpr double kUnwritten = -12345.5;
constexpr double kZeroImaginary = 0.0;

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}

bool IsComplex(TypeId t) { return t == kNumberTypeComplex64; }

void StoreElement(void *buf, size_t i, TypeId t, double real, double imag) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(real));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(real);
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(buf)[i] = static_cast<int16_t>(real);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[i] = static_cast<int32_t>(real);
      break;
    case kNumberTypeComplex64:
      reinterpret_cast<float *>(buf)[kComplexComponents * i] = static_cast<float>(real);
      reinterpret_cast<float *>(buf)[kComplexComponents * i + 1] = static_cast<float>(imag);
      break;
    default:
      ADD_FAILURE() << "bias_add test: unsupported dtype " << static_cast<int>(t);
      break;
  }
}

double LoadReal(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    case kNumberTypeInt16:
      return static_cast<double>(reinterpret_cast<const int16_t *>(buf)[i]);
    case kNumberTypeInt32:
      return static_cast<double>(reinterpret_cast<const int32_t *>(buf)[i]);
    case kNumberTypeComplex64:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[kComplexComponents * i]);
    default:
      ADD_FAILURE() << "bias_add test: unsupported dtype " << static_cast<int>(t);
      return 0.0;
  }
}

double LoadImag(const void *buf, size_t i, TypeId t) {
  if (!IsComplex(t)) {
    return kZeroImaginary;
  }
  return static_cast<double>(reinterpret_cast<const float *>(buf)[kComplexComponents * i + 1]);
}

double ErrorBoundOf(TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return kFp16Bound;
    case kNumberTypeComplex64:
      return kC64Bound;
    case kNumberTypeFloat32:
      return kFp32Bound;
    default:
      return 0.0;
  }
}

OpParameter *CreateParam() {
  auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_BiasAdd;
  return param;
}
}  // namespace

class TestDSP_BiasAdd : public DSPCommonTest {
 public:
  // One case: x over the given shape, a bias of one entry per channel, and the sum the device writes back.
  void RunBiasAddCase(TypeId dtype, const std::vector<int> &shape) {
    InitDSPRuntime();
    const int channels = shape.back();
    const size_t count = ElementsOf(shape);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *x = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, x->MallocData(allocator_));
    ASSERT_NE(x->MutableData(), nullptr);
    auto *bias = new lite::Tensor(dtype, {channels}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, bias->MallocData(allocator_));
    ASSERT_NE(bias->MutableData(), nullptr);
    inputs.push_back(x);
    inputs.push_back(bias);

    auto *output = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    outputs.push_back(output);

    std::vector<double> ref_real(count, 0.0);
    std::vector<double> ref_imag(count, kZeroImaginary);
    for (int c = 0; c < channels; ++c) {
      const double entry = static_cast<double>(c % kBiasSpan);
      StoreElement(bias->MutableData(), static_cast<size_t>(c), dtype, entry, entry);
    }
    for (size_t i = 0; i < count; ++i) {
      const double value = static_cast<double>(i % kValueSpan);
      // Only a complex element carries an imaginary half, and it walks apart from the real one so a device
      // adding the pair as one wide scalar shows up as a difference in either half.
      const double imag_value =
        IsComplex(dtype) ? value + static_cast<double>(i % kImaginaryCycle) * kImaginaryStep : kZeroImaginary;
      StoreElement(x->MutableData(), i, dtype, value, imag_value);
      const double added = static_cast<double>((i % static_cast<size_t>(channels)) % kBiasSpan);
      ref_real[i] = value + added;
      ref_imag[i] = IsComplex(dtype) ? imag_value + added : kZeroImaginary;
    }
    // Written with something no expected value can reach, so an element the device leaves alone fails.
    for (size_t i = 0; i < count; ++i) {
      StoreElement(output->MutableData(), i, dtype, kUnwritten, kUnwritten);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BiasAdd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const double bound = ErrorBoundOf(dtype);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_LE(std::abs(LoadReal(output->MutableData(), i, dtype) - ref_real[i]), bound)
        << "bias_add real part differs at element " << i;
      ASSERT_LE(std::abs(LoadImag(output->MutableData(), i, dtype) - ref_imag[i]), bound)
        << "bias_add imaginary part differs at element " << i;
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

  // A width the registry holds no kernel for: the operator is left to the CPU rather than run wrong on
  // the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BiasAdd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);
    UninitDSPRuntime();
  }

  // A contract the kernel has to turn down. The tensors are otherwise well formed, so a kernel that comes
  // back at all would run the device over a shape it reads wrongly. The output follows the shape of x unless
  // the case is about the two disagreeing.
  void ExpectRejected(TypeId dtype, const std::vector<int> &shape, int bias_entries,
                      const std::vector<int> &output_shape = {}) {
    InitDSPRuntime();
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *x = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, x->MallocData(allocator_));
    auto *bias = new lite::Tensor(dtype, {bias_entries}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, bias->MallocData(allocator_));
    inputs.push_back(x);
    inputs.push_back(bias);
    const std::vector<int> &out_shape = output_shape.empty() ? shape : output_shape;
    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BiasAdd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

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
};

TEST_F(TestDSP_BiasAdd, Fp32) { RunBiasAddCase(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}); }
TEST_F(TestDSP_BiasAdd, Fp16) { RunBiasAddCase(kNumberTypeFloat16, {kBatch, kRows, kCols, kChannels}); }
TEST_F(TestDSP_BiasAdd, Int16) { RunBiasAddCase(kNumberTypeInt16, {kBatch, kRows, kCols, kChannels}); }
TEST_F(TestDSP_BiasAdd, Int32) { RunBiasAddCase(kNumberTypeInt32, {kBatch, kRows, kCols, kChannels}); }
TEST_F(TestDSP_BiasAdd, C64) { RunBiasAddCase(kNumberTypeComplex64, {kBatch, kRows, kCols, kChannels}); }
// A rank of one is an x and a bias of the same length, added end to end.
TEST_F(TestDSP_BiasAdd, SingleAxis) { RunBiasAddCase(kNumberTypeFloat32, {kChannels}); }

TEST_F(TestDSP_BiasAdd, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_BiasAdd, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
TEST_F(TestDSP_BiasAdd, BiasShorterThanChannelsIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}, kChannels - 1);
}
TEST_F(TestDSP_BiasAdd, BiasLongerThanChannelsIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}, kChannels + 1);
}
// The highest rank the kernel carries is exercised at the boundary in both directions, so that moving the
// comparison by one either way is caught here rather than on the device.
TEST_F(TestDSP_BiasAdd, RankAtDeviceParameterLimitRuns) {
  RunBiasAddCase(kNumberTypeFloat32, std::vector<int>(kMaxRank, 2));
}
TEST_F(TestDSP_BiasAdd, RankBeyondDeviceParameterIsRejected) {
  ExpectRejected(kNumberTypeFloat32, std::vector<int>(kMaxRank + 1, 2), 2);
}
// The result is x with a bias folded into the trailing axis, so an output of any other shape would be
// written at counts the kernel never asked the device for.
TEST_F(TestDSP_BiasAdd, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}, kChannels,
                 {kBatch, kRows, kCols, kChannels + 1});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
