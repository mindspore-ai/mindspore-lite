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
#include "include/api/types.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The activation every case starts from: four rows of sixteen elements.
constexpr int64_t kRows = 4;
constexpr int64_t kCols = 16;
constexpr int64_t kLength = kRows * kCols;
// Where a case puts the axis it adds: at the front, inside, and past the end of
// what is there, the last named from the back the way a negative axis is.
constexpr int32_t kAxisFront = 0;
constexpr int32_t kAxisInside = 1;
constexpr int32_t kAxisLast = -1;
// An axis name no output can be built from, and the width no operand of this
// operator is carried in.
constexpr int32_t kAxisBeyond = 7;
constexpr int kBadAxisValue = 4;
// The byte the output is filled with before the run, so a kernel that leaves it
// alone cannot pass.
constexpr uint8_t kPoisonByte = 0x5a;
constexpr size_t kComplexComponents = 2;

std::vector<int> InsertAxisAt(const std::vector<int> &shape, int32_t axis, int value) {
  std::vector<int> longer = shape;
  const size_t position =
    (axis < 0) ? static_cast<size_t>(static_cast<int64_t>(shape.size()) + 1 + axis) : static_cast<size_t>(axis);
  longer.insert(longer.begin() + static_cast<std::ptrdiff_t>(position), value);
  return longer;
}
}  // namespace

class TestDSP_ExpandDims : public DSPCommonTest {
 public:
  // One run: the activation is filled with a count of every element in it, the
  // output is poisoned, and the operator is asked to move the elements into a
  // shape of one more axis. What it writes has to be the input, byte for byte.
  void RunCopyCase(TypeId dtype, int32_t axis) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ExpandDims;

    const std::vector<int> in_shape = {static_cast<int>(kRows), static_cast<int>(kCols)};
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < kLength; ++i) {
      StoreValue(input, i, dtype, static_cast<int>(i));
    }
    auto *dims = MakeDims({axis});
    ASSERT_NE(dims, nullptr);
    inputs.push_back(input);
    inputs.push_back(dims);

    auto *output =
      new lite::Tensor(dtype, InsertAxisAt(in_shape, axis, kAxisValue), NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    (void)memset(output->MutableData(), kPoisonByte, static_cast<size_t>(kLength * lite::DataTypeSize(dtype)));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ExpandDims};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto bytes = static_cast<size_t>(kLength * lite::DataTypeSize(dtype));
    ASSERT_EQ(0, std::memcmp(input->data(), output->data(), bytes))
      << "expand_dims did not copy dtype " << static_cast<int>(dtype);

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
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ExpandDims};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The output is the shape a case names,
  // which is the input with the axis at kAxisInside unless the case is about the
  // axis operand itself.
  void ExpectRejected(TypeId dtype, TypeId dims_dtype, const std::vector<int32_t> &axis_values,
                      const std::vector<int> &out_shape, TypeId out_dtype = kTypeUnknown, bool empty_axis = false) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ExpandDims;

    const std::vector<int> in_shape = {static_cast<int>(kRows), static_cast<int>(kCols)};
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *dims =
      new lite::Tensor(dims_dtype, {static_cast<int>(axis_values.size())}, NHWC, lite::Category::CONST_TENSOR);
    if (!empty_axis) {
      ASSERT_EQ(lite::RET_OK, dims->MallocData(allocator_));
      // The value is written in the width the operand is carried in: an int16 tensor holds two bytes an
      // element, and writing four into it would run past the buffer this case is about.
      for (size_t i = 0; i < axis_values.size(); ++i) {
        if (dims_dtype == kNumberTypeInt16) {
          reinterpret_cast<int16_t *>(dims->MutableData())[i] = static_cast<int16_t>(axis_values[i]);
        } else {
          reinterpret_cast<int32_t *>(dims->MutableData())[i] = axis_values[i];
        }
      }
    }
    inputs.push_back(input);
    inputs.push_back(dims);
    auto *output =
      new lite::Tensor(out_dtype == kTypeUnknown ? dtype : out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ExpandDims};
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
  static constexpr int kAxisValue = 1;

  lite::Tensor *MakeDims(std::vector<int32_t> values) {
    auto *tensor =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(values.size())}, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    for (size_t i = 0; i < values.size(); ++i) {
      reinterpret_cast<int32_t *>(tensor->MutableData())[i] = values[i];
    }
    return tensor;
  }

  // Element number `index` written in the width the case runs in. The complex
  // pair carries the count in its real part and the negation of it in the other.
  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, int value) {
    switch (dtype) {
      case kNumberTypeInt16:
        reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
        return;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
        return;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(static_cast<float>(value));
        return;
      case kNumberTypeComplex64: {
        auto *components = reinterpret_cast<float *>(tensor->MutableData());
        components[index * kComplexComponents] = static_cast<float>(value);
        components[index * kComplexComponents + 1] = static_cast<float>(-value);
        return;
      }
      default:
        reinterpret_cast<float *>(tensor->MutableData())[index] = static_cast<float>(value);
        return;
    }
  }
};

TEST_F(TestDSP_ExpandDims, Fp32) { RunCopyCase(kNumberTypeFloat32, kAxisInside); }
TEST_F(TestDSP_ExpandDims, Fp16) { RunCopyCase(kNumberTypeFloat16, kAxisInside); }
TEST_F(TestDSP_ExpandDims, Int32) { RunCopyCase(kNumberTypeInt32, kAxisInside); }
TEST_F(TestDSP_ExpandDims, Int16) { RunCopyCase(kNumberTypeInt16, kAxisInside); }
TEST_F(TestDSP_ExpandDims, Complex64) { RunCopyCase(kNumberTypeComplex64, kAxisInside); }
TEST_F(TestDSP_ExpandDims, AxisAtFront) { RunCopyCase(kNumberTypeFloat32, kAxisFront); }
// The axis named from the back, which is the end of what is there.
TEST_F(TestDSP_ExpandDims, AxisFromTheBack) { RunCopyCase(kNumberTypeFloat32, kAxisLast); }

// The widths the FT78 image alone carries (int8/float64) are registered under SUPPORT_FT78 and left
// untested here: an FT04 build holds no kernel for them, and the coverage belongs to that board.
TEST_F(TestDSP_ExpandDims, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
// The axis operand names an axis the output does not have.
TEST_F(TestDSP_ExpandDims, AxisBeyondOutputIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {kAxisBeyond},
                 InsertAxisAt({static_cast<int>(kRows), static_cast<int>(kCols)}, kAxisInside, 1));
}
// An output that keeps the element count but grew an axis of something other
// than one.
TEST_F(TestDSP_ExpandDims, InsertedAxisIsNotOne) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {kAxisInside},
                 {static_cast<int>(kRows), kBadAxisValue, kBadAxisValue});
}
// The axis named in a width the operator does not use.
TEST_F(TestDSP_ExpandDims, AxisWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt16, {kAxisInside},
                 InsertAxisAt({static_cast<int>(kRows), static_cast<int>(kCols)}, kAxisInside, 1));
}
// An output with as many axes as the input: nothing was inserted, so whatever
// the copy would move, it is not this operator's result.
// The device copies whole elements in the width it was told, so an output of another width would be written
// past the buffer it was given.
TEST_F(TestDSP_ExpandDims, OutputWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {kAxisInside},
                 InsertAxisAt({static_cast<int>(kRows), static_cast<int>(kCols)}, kAxisInside, 1), kNumberTypeInt16);
}
// A malformed graph may hand the axis over in an operand that holds nothing at all.
TEST_F(TestDSP_ExpandDims, EmptyAxisOperandIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {},
                 InsertAxisAt({static_cast<int>(kRows), static_cast<int>(kCols)}, kAxisInside, 1), kTypeUnknown, true);
}
TEST_F(TestDSP_ExpandDims, UnchangedRankIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {kAxisInside},
                 {static_cast<int>(kRows), static_cast<int>(kCols)});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
