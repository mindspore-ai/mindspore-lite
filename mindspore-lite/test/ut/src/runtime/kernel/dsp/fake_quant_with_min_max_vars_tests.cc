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
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The element count of every run case. 256 gives the 8 bit grid more than one
// element per step, so a wrong step size or a skipped clip shows up somewhere.
constexpr int64_t kLength = 256;
// The activations walk this closed interval, which reaches past both bounds of
// every case below so the clipping the operator promises is exercised too.
constexpr float kDataLow = -2.0f;
constexpr float kDataHigh = 12.0f;
// The bounds of the three run cases. The pair that straddles zero leaves the zero point where the defaults put it,
// and the pair that does not asks the kernel to offset it.
constexpr float kZeroMin = 0.0f;
constexpr float kSpanMax = 10.0f;
constexpr float kHalfSpanMax = 5.0f;
constexpr float kOffsetMin = -3.0f;
constexpr float kOffsetMax = 2.0f;
// What the kernel hands the device for num_bits=8 and narrow_range=false.
constexpr int kQuantMin = 0;
constexpr int kQuantMax = 255;
constexpr float kFp32ErrBound = 1e-4f;
// The bound has to stay under one step of the grid (~0.02 here), or a result that landed on the neighbour step
// would still pass.
constexpr float kFp16ErrBound = 1e-2f;
constexpr size_t kAllInputs = 3;
constexpr size_t kMissingBound = 2;

// The reference the device implements: clip into the range the grid covers, snap
// to the grid, and come back. roundf rounds away from zero, which is the
// rounding the kernel uses.
float FakeQuantReference(float value, float min_bound, float max_bound) {
  const float scale = (max_bound - min_bound) / static_cast<float>(kQuantMax - kQuantMin);
  const float raw_zp = static_cast<float>(kQuantMin) - min_bound / scale;
  const float clipped_zp =
    std::floor(std::fmin(std::fmax(raw_zp, static_cast<float>(kQuantMin)), static_cast<float>(kQuantMax)) + 0.5f);
  const float near_min = static_cast<float>(kQuantMin - static_cast<int>(clipped_zp)) * scale;
  const float near_max = static_cast<float>(kQuantMax - static_cast<int>(clipped_zp)) * scale;
  const float clipped = std::fmin(std::fmax(value, near_min), near_max);
  return std::round((clipped - near_min) / scale) * scale + near_min;
}
}  // namespace

class TestDSP_FakeQuantWithMinMaxVars : public DSPCommonTest {
 public:
  void RunFakeQuantCase(TypeId dtype, float min_bound, float max_bound, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FakeQuantWithMinMaxVars;

    auto *input = new lite::Tensor(dtype, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < kLength; ++i) {
      const float value = kDataLow + (kDataHigh - kDataLow) * static_cast<float>(i) / static_cast<float>(kLength - 1);
      StoreValue(input, i, dtype, value);
    }
    auto *min_tensor = MakeBound(min_bound);
    auto *max_tensor = MakeBound(max_bound);
    ASSERT_NE(min_tensor, nullptr);
    ASSERT_NE(max_tensor, nullptr);
    inputs.push_back(input);
    inputs.push_back(min_tensor);
    inputs.push_back(max_tensor);

    auto *output = new lite::Tensor(dtype, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FakeQuantWithMinMaxVars};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t i = 0; i < kLength; ++i) {
      const float read = LoadValue(input, i, dtype);
      const float expected = FakeQuantReference(read, min_bound, max_bound);
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "fake_quant differs at element " << i;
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

  // A key the registry holds nothing for: the operator is left to the CPU rather
  // than run wrong on the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    inputs.push_back(new lite::Tensor(dtype, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, {1}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, {1}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR));
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FakeQuantWithMinMaxVars};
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
  // The bounds are given in the shape the case asks for; a short input list is
  // what the arity case builds.
  void ExpectRejected(TypeId dtype, TypeId bound_dtype, int64_t bound_elements, size_t input_count,
                      TypeId out_dtype = kNumberTypeFloat32) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    std::vector<lite::Tensor *> owned;
    auto *input = new lite::Tensor(dtype, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *min_tensor =
      new lite::Tensor(bound_dtype, {static_cast<int>(bound_elements)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, min_tensor->MallocData(allocator_));
    auto *max_tensor =
      new lite::Tensor(bound_dtype, {static_cast<int>(bound_elements)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, max_tensor->MallocData(allocator_));
    StoreValue(min_tensor, 0, bound_dtype, kZeroMin);
    StoreValue(max_tensor, 0, bound_dtype, kSpanMax);
    // A short list leaves a bound out of the operator, so the tensors are
    // collected here rather than from the list the kernel is handed.
    owned.push_back(input);
    owned.push_back(min_tensor);
    owned.push_back(max_tensor);
    inputs.push_back(input);
    if (input_count >= kMissingBound) {
      inputs.push_back(min_tensor);
    }
    if (input_count >= kAllInputs) {
      inputs.push_back(max_tensor);
    }
    auto *output = new lite::Tensor(out_dtype, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);
    owned.push_back(output);

    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FakeQuantWithMinMaxVars;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FakeQuantWithMinMaxVars};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete ctx;
    for (auto *tensor : owned) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  // Bounds the kernel cannot make a grid out of: an empty range reaches the library as a division by zero. A
  // known range is refused at creation, which is where a refusal still leaves the operator to the CPU.
  void ExpectBoundsRejected(float min_bound, float max_bound) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FakeQuantWithMinMaxVars;
    auto *input = new lite::Tensor(kNumberTypeFloat32, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *min_tensor = MakeBound(min_bound);
    auto *max_tensor = MakeBound(max_bound);
    ASSERT_NE(min_tensor, nullptr);
    ASSERT_NE(max_tensor, nullptr);
    inputs.push_back(input);
    inputs.push_back(min_tensor);
    inputs.push_back(max_tensor);
    auto *output =
      new lite::Tensor(kNumberTypeFloat32, {static_cast<int>(kLength)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                             schema::PrimitiveType_FakeQuantWithMinMaxVars};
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

 private:
  lite::Tensor *MakeBound(float value) {
    auto *tensor = new lite::Tensor(kNumberTypeFloat32, {1}, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    StoreValue(tensor, 0, tensor->data_type(), value);
    return tensor;
  }

  // The two widths the operator is registered for, read and written one element
  // at a time so a case states what value it means rather than how it is stored.
  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    if (dtype == kNumberTypeFloat32) {
      return reinterpret_cast<const float *>(tensor->data())[index];
    }
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    }
    reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
  }
};

TEST_F(TestDSP_FakeQuantWithMinMaxVars, Fp32) {
  RunFakeQuantCase(kNumberTypeFloat32, kZeroMin, kSpanMax, kFp32ErrBound);
}
TEST_F(TestDSP_FakeQuantWithMinMaxVars, Fp16) {
  RunFakeQuantCase(kNumberTypeFloat16, kZeroMin, kHalfSpanMax, kFp16ErrBound);
}
// A range that does not straddle zero, so the zero point is no longer nothing.
TEST_F(TestDSP_FakeQuantWithMinMaxVars, BoundsAwayFromZero) {
  RunFakeQuantCase(kNumberTypeFloat32, kOffsetMin, kOffsetMax, kFp32ErrBound);
}

TEST_F(TestDSP_FakeQuantWithMinMaxVars, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_FakeQuantWithMinMaxVars, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_FakeQuantWithMinMaxVars, MissingBoundsAreRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, 1, kMissingBound);
}
TEST_F(TestDSP_FakeQuantWithMinMaxVars, BoundIsNotAScalar) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, 2, kAllInputs);
}
TEST_F(TestDSP_FakeQuantWithMinMaxVars, BoundWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, 1, kAllInputs);
}
TEST_F(TestDSP_FakeQuantWithMinMaxVars, OutputWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, 1, kAllInputs, kNumberTypeFloat16);
}
TEST_F(TestDSP_FakeQuantWithMinMaxVars, EqualBoundsAreRejected) { ExpectBoundsRejected(kSpanMax, kSpanMax); }
TEST_F(TestDSP_FakeQuantWithMinMaxVars, ReversedBoundsAreRejected) { ExpectBoundsRejected(kSpanMax, kZeroMin); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
