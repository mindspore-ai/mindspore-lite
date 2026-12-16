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
// The element count of every run case, walked once by the two operands.
constexpr int64_t kLength = 512;
constexpr int64_t kRows = 8;
constexpr int64_t kCols = kLength / kRows;
// The dividends sweep this closed interval, which crosses zero so that both
// signs of the floor are met.
constexpr float kLeftLow = -6.0f;
constexpr float kLeftSpan = 12.0f;
// The divisors sweep an interval of their own, kept away from zero: the operator
// is a remainder, and a zero divisor is not something a case should ask about.
constexpr float kRightLow = 1.5f;
constexpr float kRightSpan = 2.0f;
// How far apart the divisors of consecutive rows are, in the row case.
constexpr float kRowDivisorStep = 0.25f;
// Which of the three ways the second operand is spread over the first.
constexpr int kDivisorPerElement = 0;
constexpr int kDivisorPerRow = 1;
constexpr int kDivisorSingle = 2;
// The bounds the device library holds itself to for this operator: exact for the
// full width, and loose enough for a half to cover the two roundings the
// remainder picks up on the way through a narrower type.
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr size_t kMaxRank = 8;
constexpr int64_t kShortLength = 64;

float DivisorOf(int mode, int64_t index) {
  if (mode == kDivisorSingle) {
    return kRightLow;
  }
  if (mode == kDivisorPerRow) {
    return kRightLow + kRowDivisorStep * static_cast<float>(index);
  }
  return kRightLow + kRightSpan * static_cast<float>(index) / static_cast<float>(kLength - 1);
}

// Which element of the second operand an element of the result is paired with:
// the whole activation shares one divisor in the scalar case, a row shares one in
// the row case, and otherwise the two operands are walked side by side.
int64_t DivisorIndex(int mode, int64_t index, int64_t columns) {
  if (mode == kDivisorSingle) {
    return 0;
  }
  if (mode == kDivisorPerRow) {
    return index / columns;
  }
  return index;
}
}  // namespace

class TestDSP_FloorMod : public DSPCommonTest {
 public:
  // One run of the operator: the operands are laid out as the shapes say, the
  // second spread over the first in the way the mode names, and every element of
  // the result is compared against the remainder of the two values read back.
  void RunFloorModCase(TypeId dtype, const std::vector<int> &shape0, const std::vector<int> &shape1, int mode,
                       float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FloorMod;

    auto *input0 = new lite::Tensor(dtype, shape0, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
    auto *input1 = new lite::Tensor(dtype, shape1, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
    const auto count = input0->ElementsNum();
    for (int64_t i = 0; i < count; ++i) {
      const float left = kLeftLow + kLeftSpan * static_cast<float>(i) / static_cast<float>(count - 1);
      StoreValue(input0, i, dtype, left);
    }
    for (int64_t i = 0; i < input1->ElementsNum(); ++i) {
      StoreValue(input1, i, dtype, DivisorOf(mode, i));
    }
    inputs.push_back(input0);
    inputs.push_back(input1);

    auto *output = new lite::Tensor(dtype, input0->shape(), NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FloorMod};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t i = 0; i < count; ++i) {
      const float left = LoadValue(input0, i, dtype);
      const float right = LoadValue(input1, DivisorIndex(mode, i, kCols), dtype);
      const float expected = left - std::floor(left / right) * right;
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "floor_mod differs at element " << i;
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
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FloorMod};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A description of the operator that no device run can serve. The shapes are
  // the ones the case is about; the dtypes stand in for the operand widths.
  void ExpectRejected(TypeId dtype, TypeId other_dtype, TypeId out_dtype, const std::vector<int> &shape0,
                      const std::vector<int> &shape1) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FloorMod;
    // A case that is turned down never reaches the buffers, so nothing is
    // allocated for it: an axis of nothing would not allocate anyway, and the
    // kernel has to refuse the shape before it looks for data.
    auto *input0 = new lite::Tensor(dtype, shape0, NHWC, lite::Category::CONST_TENSOR);
    auto *input1 = new lite::Tensor(other_dtype, shape1, NHWC, lite::Category::CONST_TENSOR);
    inputs.push_back(input0);
    inputs.push_back(input1);
    auto *output = new lite::Tensor(out_dtype, shape0, NHWC, lite::Category::CONST_TENSOR);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FloorMod};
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

TEST_F(TestDSP_FloorMod, Fp32) {
  RunFloorModCase(kNumberTypeFloat32, {static_cast<int>(kLength)}, {static_cast<int>(kLength)}, kDivisorPerElement,
                  kFp32ErrBound);
}
TEST_F(TestDSP_FloorMod, Fp16) {
  RunFloorModCase(kNumberTypeFloat16, {static_cast<int>(kLength)}, {static_cast<int>(kLength)}, kDivisorPerElement,
                  kFp16ErrBound);
}
// One divisor per row, broadcast across the columns of that row.
TEST_F(TestDSP_FloorMod, BroadcastRows) {
  RunFloorModCase(kNumberTypeFloat32, {static_cast<int>(kRows), static_cast<int>(kCols)}, {static_cast<int>(kRows), 1},
                  kDivisorPerRow, kFp32ErrBound);
}
// A single divisor for the whole activation, reached by a shape of one axis.
TEST_F(TestDSP_FloorMod, BroadcastScalar) {
  RunFloorModCase(kNumberTypeFloat32, {static_cast<int>(kLength)}, {1}, kDivisorSingle, kFp32ErrBound);
}

TEST_F(TestDSP_FloorMod, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
// The widths the FT78 image alone carries (float64) are registered under SUPPORT_FT78 and left
// untested here: an FT04 build holds no kernel for them, and the coverage belongs to that board.
// The device is told one dtype and reads both buffers with it.
TEST_F(TestDSP_FloorMod, MixedOperandWidthsAreRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, kNumberTypeFloat32, {static_cast<int>(kShortLength)},
                 {static_cast<int>(kShortLength)});
}
TEST_F(TestDSP_FloorMod, OutputWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat16, {static_cast<int>(kShortLength)},
                 {static_cast<int>(kShortLength)});
}
// Two axes that no broadcast can reconcile.
TEST_F(TestDSP_FloorMod, IncompatibleAxesAreRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {2, static_cast<int>(kShortLength)},
                 {3, static_cast<int>(kShortLength)});
}
// The result the two inputs broadcast to has rank nine, which does not fit the
// eight axes the device packs into its parameter block.
TEST_F(TestDSP_FloorMod, RankBeyondDeviceAxesIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32,
                 {1, 1, 1, 1, 1, 1, 1, 1, static_cast<int>(kMaxRank)},
                 {1, 1, 1, 1, 1, 1, 1, 1, static_cast<int>(kMaxRank)});
}
// An axis of nothing: there is no element to write, and the shape the broadcast
// reaches is empty whatever the other operand holds.
TEST_F(TestDSP_FloorMod, EmptyAxisIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {0, static_cast<int>(kShortLength)},
                 {1, static_cast<int>(kShortLength)});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
