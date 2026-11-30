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
#include "nnacl_c/pow_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kLength = 256;
// The gradient runs over both signs and an exact zero; the forward operand stays positive, which is the side
// of a power the gradient is taken of.
constexpr size_t kGradCycle = 5;
constexpr int kGradCenter = 2;
constexpr size_t kOperandCycle = 4;
constexpr double kOperandBase = 1.0;
// The plain case is the power itself: scale one, shift zero.
constexpr float kSquarePower = 2.0f;
constexpr float kIdentityScale = 1.0f;
constexpr float kNoShift = 0.0f;
// The second case moves the exponent off two and takes the base through a scale and a shift, so neither the
// factor in front of the power nor the base can be passed through unchanged. The scale matters twice there,
// in front of the gradient and inside the base, and a kernel that read it as a constant one would still be
// right at scale one.
constexpr float kShiftedPower = 3.0f;
constexpr float kShiftedScale = 2.0f;
constexpr float kShiftedShift = 1.0f;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-2f;

double LoadAsDouble(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    default:
      ADD_FAILURE() << "power_grad test: no value was stored for dtype " << static_cast<int>(t) << ".";
      return 0.0;
  }
}

void StoreInput(void *buf, size_t i, TypeId t, double v) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(v);
      break;
    default:
      ADD_FAILURE() << "power_grad test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

double GradValueOf(size_t i) { return static_cast<double>(static_cast<int>(i % kGradCycle) - kGradCenter); }

double OperandValueOf(size_t i) { return kOperandBase + static_cast<double>(i % kOperandCycle); }

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}
}  // namespace

class TestDSP_PowerGrad : public DSPCommonTest {
 public:
  // One case: an incoming gradient taken against the forward operand it was computed with.
  void RunPowerGradCase(TypeId dtype, float power, float scale, float shift) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    const size_t n = ElementsOf(shape);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = reinterpret_cast<PowParameter *>(malloc(sizeof(PowParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(PowParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_PowerGrad;
    param->power_ = power;
    param->scale_ = scale;
    param->shift_ = shift;

    auto *dy = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    auto *x = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, x->MallocData(allocator_));
    for (size_t i = 0; i < n; ++i) {
      StoreInput(dy->MutableData(), i, dtype, GradValueOf(i));
      StoreInput(x->MutableData(), i, dtype, OperandValueOf(i));
    }
    inputs.push_back(dy);
    inputs.push_back(x);

    auto *dx = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dx->MallocData(allocator_));
    ASSERT_NE(dx->MutableData(), nullptr);
    std::memset(dx->MutableData(), 0, n * lite::DataTypeSize(dtype));
    outputs.push_back(dx);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PowerGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < n; ++i) {
      const auto grad = GradValueOf(i);
      const auto value = OperandValueOf(i);
      const auto base = static_cast<double>(scale) * value + static_cast<double>(shift);
      const auto expected = static_cast<double>(power) * static_cast<double>(scale) * grad *
                            std::pow(base, static_cast<double>(power) - 1.0);
      const auto actual = LoadAsDouble(dx->MutableData(), i, dtype);
      const float abs_tol = (dtype == kNumberTypeFloat16) ? kFp16ErrBound : kFp32ErrBound;
      ASSERT_LE(std::fabs(actual - expected), abs_tol * std::max(1.0, std::fabs(expected)))
        << "power_grad differs at element " << i;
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
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PowerGrad};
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
  void ExpectRejected(TypeId dy_dtype, TypeId x_dtype, TypeId out_dtype, const std::vector<int> &dy_shape,
                      const std::vector<int> &x_shape, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dy_dtype, dy_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(x_dtype, x_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(out_dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = reinterpret_cast<PowParameter *>(malloc(sizeof(PowParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(PowParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_PowerGrad;
    param->power_ = kSquarePower;
    param->scale_ = kIdentityScale;
    param->shift_ = kNoShift;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dy_dtype, NHWC, schema::PrimitiveType_PowerGrad};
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

TEST_F(TestDSP_PowerGrad, Fp32) { RunPowerGradCase(kNumberTypeFloat32, kSquarePower, kIdentityScale, kNoShift); }
TEST_F(TestDSP_PowerGrad, Fp16) { RunPowerGradCase(kNumberTypeFloat16, kSquarePower, kIdentityScale, kNoShift); }
// A different exponent, and a base taken through a scale that is not one: the factor in front of the power and
// the base it is raised from both carry it.
TEST_F(TestDSP_PowerGrad, Fp32ShiftedBase) {
  RunPowerGradCase(kNumberTypeFloat32, kShiftedPower, kShiftedScale, kShiftedShift);
}

TEST_F(TestDSP_PowerGrad, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_PowerGrad, Int16IsRejected) { ExpectNoKernel(kNumberTypeInt16); }
TEST_F(TestDSP_PowerGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_PowerGrad, OperandWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32, {kLength}, {kLength}, {kLength});
}
TEST_F(TestDSP_PowerGrad, OutputWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeInt32, {kLength}, {kLength}, {kLength});
}
// The gradient is taken element by element against the operand it was computed with, so the two cannot
// describe different layouts.
TEST_F(TestDSP_PowerGrad, OperandShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength / 2}, {kLength});
}
TEST_F(TestDSP_PowerGrad, OutputShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength}, {kLength / 2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
