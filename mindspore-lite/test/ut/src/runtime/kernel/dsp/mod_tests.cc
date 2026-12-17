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
// Four rows of eight remainders, taken against one divisor row: a remainder taken from the neighbour row cannot pass.
constexpr int kRows = 4;
constexpr int kCols = 8;
// The dividend walks both signs, so a remainder of the wrong sign shows up.
constexpr int kDividendCycle = 23;
constexpr int kDividendMiddle = 11;
constexpr float kDividendStep = 0.5f;
constexpr int kDividendStride = 11;
// The divisor never reaches zero: the device divides by it.
constexpr int kDivisorCycle = 5;
constexpr int kDivisorBias = 1;
constexpr int kDivisorStride = 7;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-3f;

int32_t DividendAt(int64_t index) {
  return static_cast<int32_t>((index * kDividendStride) % kDividendCycle - kDividendMiddle);
}

int32_t DivisorAt(int64_t index) {
  return static_cast<int32_t>((index * kDivisorStride) % kDivisorCycle + kDivisorBias);
}

// The dividend a float case hands over: the whole numbers above are exact under any fraction handling the device might
// use, so the float cases walk half steps as well and a remainder that scaled before taking the fraction shows up.
float DividendValue(int64_t index, TypeId dtype) {
  const auto value = static_cast<float>(DividendAt(index));
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeFloat16) {
    return value * kDividendStep;
  }
  return value;
}
}  // namespace

class TestDSP_Mod : public DSPCommonTest {
 public:
  // One remainder pass: every element is read back against the remainder of its own dividend and divisor.
  void RunModCase(TypeId dtype, const std::vector<int> &x_shape, const std::vector<int> &y_shape,
                  const std::vector<int> &out_shape, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Mod;

    auto *dividend = new lite::Tensor(dtype, x_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dividend->MallocData(allocator_));
    for (int64_t i = 0; i < dividend->ElementsNum(); ++i) {
      StoreValue(dividend, i, dtype, DividendValue(i, dtype));
    }
    auto *divisor = new lite::Tensor(dtype, y_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, divisor->MallocData(allocator_));
    for (int64_t i = 0; i < divisor->ElementsNum(); ++i) {
      StoreValue(divisor, i, dtype, static_cast<float>(DivisorAt(i)));
    }
    inputs.push_back(dividend);
    inputs.push_back(divisor);

    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Mod};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const int64_t divisor_length = divisor->ElementsNum();
    for (int64_t i = 0; i < dividend->ElementsNum(); ++i) {
      const float left = LoadValue(dividend, i, dtype);
      const float right = LoadValue(divisor, i % divisor_length, dtype);
      const float expected = std::fmod(left, right);
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance)
        << "mod differs at element " << i << " (" << left << " % " << right << ")";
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

  // A description the kernel turns down. The tensors are built as the case names them and never filled.
  void ExpectRejected(TypeId dtype, const std::vector<int> &x_shape, const std::vector<int> &y_shape,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Mod;

    inputs.push_back(new lite::Tensor(dtype, x_shape, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(dtype, y_shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Mod};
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

 private:
  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    switch (dtype) {
      case kNumberTypeFloat32:
        return reinterpret_cast<const float *>(tensor->data())[index];
      case kNumberTypeFloat16:
        return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
      case kNumberTypeInt32:
        return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
      default:
        return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    }
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    switch (dtype) {
      case kNumberTypeFloat32:
        reinterpret_cast<float *>(tensor->MutableData())[index] = value;
        return;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
        return;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
        return;
      default:
        reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
        return;
    }
  }
};

TEST_F(TestDSP_Mod, Fp32) { RunModCase(kNumberTypeFloat32, {kRows, kCols}, {kCols}, {kRows, kCols}, kFp32ErrBound); }
TEST_F(TestDSP_Mod, Fp16) { RunModCase(kNumberTypeFloat16, {kRows, kCols}, {kCols}, {kRows, kCols}, kFp16ErrBound); }
TEST_F(TestDSP_Mod, Int32) { RunModCase(kNumberTypeInt32, {kRows, kCols}, {kCols}, {kRows, kCols}, 0.0f); }
TEST_F(TestDSP_Mod, Int16) { RunModCase(kNumberTypeInt16, {kRows, kCols}, {kCols}, {kRows, kCols}, 0.0f); }
// A divisor that holds one value is the one that grows to the shape of the dividend.
TEST_F(TestDSP_Mod, Fp32SingleDivisor) {
  RunModCase(kNumberTypeFloat32, {kRows, kCols}, {1}, {kRows, kCols}, kFp32ErrBound);
}
// Two operands that grow along different axes have no shape in common.
TEST_F(TestDSP_Mod, NonBroadcastableIsRejected) { ExpectRejected(kNumberTypeFloat32, {2, 3}, {4}, {2, 3}); }
// The result is the broadcast shape, so a tensor of another shape is not the result.
TEST_F(TestDSP_Mod, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kRows, kCols}, {kCols}, {kRows, kCols - 1});
}
// An axis where both operands are one holds a single element: a wider result would have the device read past both
// buffers, so the result has to be the larger of the two operand extents on every axis.
TEST_F(TestDSP_Mod, OversizedResultIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {1, kCols}, {1, kCols}, {2, kCols});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
