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

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kLength = 256;
constexpr double kIsOne = 1.0;

double LoadAsDouble(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    default:
      // A release build compiles assert away, and a reference of zeroes would then be compared
      // against itself, so this has to fail the test rather than quieten down.
      ADD_FAILURE() << "log_grad test: unsupported dtype " << static_cast<int>(t);
      return 0.0;
  }
}

void StoreValue(void *buf, size_t i, TypeId t, double v) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(v);
      break;
    default:
      ADD_FAILURE() << "log_grad test: unsupported dtype " << static_cast<int>(t);
      break;
  }
}

// The derivative of log, which the chain rule hands the incoming gradient divided by the forward input.
void RefLogGrad(const void *dy, const void *x, void *out, size_t n, TypeId t) {
  for (size_t i = 0; i < n; ++i) {
    StoreValue(out, i, t, LoadAsDouble(dy, i, t) / LoadAsDouble(x, i, t));
  }
}
}  // namespace

class TestDSP_LogGrad : public DSPCommonTest {
 public:
  // One case: dy and x over the same shape, and dx the elementwise quotient of the two.
  void RunLogGradCase(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    const size_t n = shape[0];

    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_LogGrad;

    auto *dy = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *x = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, x->MallocData(allocator_));
    for (size_t i = 0; i < n; ++i) {
      // x stays clear of zero, which log itself was never taken at and the quotient would not survive.
      StoreValue(dy->MutableData(), i, dtype, static_cast<double>(i % 7) + kIsOne);
      StoreValue(x->MutableData(), i, dtype, static_cast<double>(i % 100) + kIsOne);
    }

    auto *dx = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dx->MallocData(allocator_));
    std::vector<uint8_t> ref(n * lite::DataTypeSize(dtype), 0);
    RefLogGrad(dy->MutableData(), x->MutableData(), ref.data(), n, dtype);

    std::vector<lite::Tensor *> inputs = {dy, x};
    std::vector<lite::Tensor *> outputs = {dx};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LogGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // The quotient is only as wide as the type it is stored in, so fp16 gets the wider bound.
    const double abs_tol = (dtype == kNumberTypeFloat16) ? 5e-2 : 1e-4;
    for (size_t i = 0; i < n; ++i) {
      const double got = LoadAsDouble(dx->MutableData(), i, dtype);
      const double expect = LoadAsDouble(ref.data(), i, dtype);
      ASSERT_LE(std::fabs(got - expect), abs_tol) << "log_grad differs at element " << i;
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

  // A dtype the device has no gradient-of-log kernel for: the operator is left to the CPU.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LogGrad};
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

  // A key the registry does hold, met by tensors the kernel itself turns down.
  void ExpectRejected(TypeId dtype, TypeId x_dtype, TypeId dx_dtype, const std::vector<int> &x_shape,
                      const std::vector<int> &dx_shape) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(x_dtype, x_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dx_dtype, dx_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_LogGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LogGrad};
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
};

TEST_F(TestDSP_LogGrad, Fp32) { RunLogGradCase(kNumberTypeFloat32); }
TEST_F(TestDSP_LogGrad, Fp16) { RunLogGradCase(kNumberTypeFloat16); }

TEST_F(TestDSP_LogGrad, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_LogGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_LogGrad, OperandWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32, {kLength}, {kLength});
}
TEST_F(TestDSP_LogGrad, ResultWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeInt32, {kLength}, {kLength});
}
TEST_F(TestDSP_LogGrad, OperandShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength / 2, 2}, {kLength});
}
// The case the device would not survive: fewer elements to read than the length it is handed walks past them.
TEST_F(TestDSP_LogGrad, OperandCountDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength / 2}, {kLength});
}
TEST_F(TestDSP_LogGrad, ResultShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength, 1});
}
// The same on the buffer the device writes into: a shorter dx would be written past its end.
TEST_F(TestDSP_LogGrad, ResultCountDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength / 2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
