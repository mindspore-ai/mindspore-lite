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
constexpr int kScalarLength = 1;
// The operand walks this many values from a base in a step; both are positive, so a fractional exponent would
// still have a base the power is defined over.
constexpr double kInputBase = 0.5;
constexpr double kInputStep = 0.5;
constexpr size_t kInputCycle = 8;
// The exponent stays a small whole number, which keeps the result inside the width it is written in and lets an
// integer operand be raised without leaving the integers.
constexpr double kExponentBase = 1.0;
constexpr size_t kExponentCycle = 3;
// The exponent of the broadcast case, read once and applied to every element.
constexpr double kBroadcastExponent = 2.0;
// The affine transform applied before the power. Kept at the identity for the plain cases: with an integer
// operand the device truncates both of these to the width it reads.
constexpr float kIdentityScale = 1.0f;
constexpr float kIdentityShift = 0.0f;
// An affine transform that is not the identity: with these in place a kernel that dropped the scale, or read
// the two in each other's place, cannot hide behind the values the plain cases hand it.
constexpr float kAffineScale = 2.0f;
constexpr float kAffineShift = 1.0f;
// A fraction, which is what an integer operand cannot carry.
constexpr float kFractionalScale = 0.5f;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-2f;

bool IsReal(TypeId t) { return t == kNumberTypeFloat16 || t == kNumberTypeFloat32; }

double LoadAsDouble(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    case kNumberTypeInt16:
      return static_cast<double>(reinterpret_cast<const int16_t *>(buf)[i]);
    case kNumberTypeInt32:
      return static_cast<double>(reinterpret_cast<const int32_t *>(buf)[i]);
    default:
      ADD_FAILURE() << "pow_fusion test: no value was stored for dtype " << static_cast<int>(t) << ".";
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
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(buf)[i] = static_cast<int16_t>(v);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[i] = static_cast<int32_t>(v);
      break;
    default:
      ADD_FAILURE() << "pow_fusion test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

// The operand value at an element: the same shape of spread for the two families of width.
double OperandValueOf(size_t i, TypeId t) {
  if (IsReal(t)) {
    return kInputBase + static_cast<double>(i % kInputCycle) * kInputStep;
  }
  return static_cast<double>(static_cast<int>(i % kInputCycle) + 1);
}

double ExponentValueOf(size_t i) { return kExponentBase + static_cast<double>(i % kExponentCycle); }

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}
}  // namespace

class TestDSP_PowFusion : public DSPCommonTest {
 public:
  // One case: an operand raised by an exponent that either lines up with it or is carried over it, through
  // scale * input + shift first.
  void RunPowFusionCase(TypeId dtype, const std::vector<int> &shape, const std::vector<int> &exponent_shape,
                        float scale, float shift) {
    InitDSPRuntime();
    const size_t n = ElementsOf(shape);
    const bool broadcast = shape != exponent_shape;
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = reinterpret_cast<PowParameter *>(malloc(sizeof(PowParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(PowParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_PowFusion;
    param->scale_ = scale;
    param->shift_ = shift;

    auto *input = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (size_t i = 0; i < n; ++i) {
      StoreInput(input->MutableData(), i, dtype, OperandValueOf(i, dtype));
    }
    inputs.push_back(input);

    auto *exponent = new lite::Tensor(dtype, exponent_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, exponent->MallocData(allocator_));
    for (size_t i = 0; i < ElementsOf(exponent_shape); ++i) {
      StoreInput(exponent->MutableData(), i, dtype, broadcast ? kBroadcastExponent : ExponentValueOf(i));
    }
    inputs.push_back(exponent);

    auto *output = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, n * lite::DataTypeSize(dtype));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PowFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < n; ++i) {
      const auto value = OperandValueOf(i, dtype);
      const auto power = broadcast ? kBroadcastExponent : ExponentValueOf(i);
      const auto base = static_cast<double>(scale) * value + static_cast<double>(shift);
      const auto raised = std::pow(base, power);
      // Over an integer operand the device rounds the raised value back to the width it read, so the reference
      // rounds the same way and the two can be compared exactly.
      const double expected = IsReal(dtype) ? raised : std::round(raised);
      const double actual = LoadAsDouble(output->MutableData(), i, dtype);
      if (IsReal(dtype)) {
        const float abs_tol = (dtype == kNumberTypeFloat16) ? kFp16ErrBound : kFp32ErrBound;
        ASSERT_LE(std::fabs(actual - expected), abs_tol * std::max(1.0, std::fabs(expected)))
          << "pow_fusion differs at element " << i;
      } else {
        ASSERT_EQ(actual, expected) << "pow_fusion differs at element " << i;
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
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PowFusion};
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

  // A key the registry does hold, met by a description the kernel itself turns down. Everything the case is
  // not about stays at the identity the accepted cases use, so that one contract is the one being tested.
  void ExpectRejected(TypeId dtype, TypeId exponent_dtype, TypeId out_dtype, const std::vector<int> &shape,
                      const std::vector<int> &exponent_shape, const std::vector<int> &out_shape,
                      float scale = kIdentityScale) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(exponent_dtype, exponent_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(out_dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = reinterpret_cast<PowParameter *>(malloc(sizeof(PowParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(PowParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_PowFusion;
    param->scale_ = scale;
    param->shift_ = kIdentityShift;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PowFusion};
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

TEST_F(TestDSP_PowFusion, Fp32) {
  RunPowFusionCase(kNumberTypeFloat32, {kLength}, {kLength}, kIdentityScale, kIdentityShift);
}
TEST_F(TestDSP_PowFusion, Fp16) {
  RunPowFusionCase(kNumberTypeFloat16, {kLength}, {kLength}, kIdentityScale, kIdentityShift);
}
TEST_F(TestDSP_PowFusion, Int16) {
  RunPowFusionCase(kNumberTypeInt16, {kLength}, {kLength}, kIdentityScale, kIdentityShift);
}
TEST_F(TestDSP_PowFusion, Int32) {
  RunPowFusionCase(kNumberTypeInt32, {kLength}, {kLength}, kIdentityScale, kIdentityShift);
}
// One exponent carried over the whole operand, which is the shape the device is told about separately.
TEST_F(TestDSP_PowFusion, ScalarExponent) {
  RunPowFusionCase(kNumberTypeFloat32, {kLength}, {kScalarLength}, kIdentityScale, kIdentityShift);
}
// The operand put through an affine transform before it is raised, so that both constants travel to the device.
TEST_F(TestDSP_PowFusion, Fp32AffineBase) {
  RunPowFusionCase(kNumberTypeFloat32, {kLength}, {kLength}, kAffineScale, kAffineShift);
}

TEST_F(TestDSP_PowFusion, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
// The FT04 library has no complex power kernel, so the pair width stays unregistered.
TEST_F(TestDSP_PowFusion, Complex64IsRejected) { ExpectNoKernel(kNumberTypeComplex64); }
TEST_F(TestDSP_PowFusion, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
TEST_F(TestDSP_PowFusion, OutputWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeInt32, {kLength}, {kLength}, {kLength});
}
TEST_F(TestDSP_PowFusion, ExponentWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32, {kLength}, {kLength}, {kLength});
}
// An exponent that is neither the operand's shape nor a single value has no rule on the device.
TEST_F(TestDSP_PowFusion, ExponentShapeIsNotAlignedIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength / 2}, {kLength});
}
TEST_F(TestDSP_PowFusion, OutputShapeDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength}, {kLength / 2});
}
// Over a whole-number operand the device reads the two affine constants in that width, so a fraction loses its
// part below the point rather than being applied. That is a different function, and the CPU has it.
TEST_F(TestDSP_PowFusion, IntegerOperandWithFractionalScaleIsRejected) {
  ExpectRejected(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeInt32, {kLength}, {kLength}, {kLength},
                 kFractionalScale);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
