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
#include <array>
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
constexpr size_t kMaxRank = 8;
// The length of an axis of the tallest shape the kernel runs, kept short so that eight of them still fit in
// a few hundred elements.
constexpr int kTallAxis = 2;
constexpr int kBroadcastUnit = 1;
constexpr int8_t kIsFalse = 0;
constexpr int8_t kIsTrue = 1;
// Neither verdict, so an element the device left untouched cannot pass as a true one.
constexpr int8_t kUnwritten = static_cast<int8_t>(0xFF);
// The generators, named so that both verdicts show up along every axis: the left operand counts up to
// kInputValueModulus, the right one steps through kCycleSlots values kCycleStride apart.
constexpr size_t kInputValueModulus = 128;
constexpr size_t kCycleSlots = 5;
constexpr size_t kCycleStride = 40;

// Load one element as double, for any input dtype the kernel accepts.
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
      // A release build compiles assert away, and a reference of zeroes would then be compared
      // against itself, so this has to fail the test rather than quieten down.
      ADD_FAILURE() << "greater test: unsupported input dtype " << static_cast<int>(t);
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
      ADD_FAILURE() << "greater test: unsupported input dtype " << static_cast<int>(t);
      break;
  }
}

// Numpy-style alignment of the shorter shape, kept here so the test states the expectation it checks.
std::vector<int> PadLeft(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank - shape.size(), kBroadcastUnit);
  padded.insert(padded.end(), shape.begin(), shape.end());
  return padded;
}

std::vector<int> BroadcastShape(const std::vector<int> &left, const std::vector<int> &right) {
  const size_t rank = std::max(left.size(), right.size());
  std::vector<int> result(rank, kBroadcastUnit);
  const std::array<const std::vector<int> *, 2> shapes = {&left, &right};
  for (const auto *shape : shapes) {
    const auto padded = PadLeft(*shape, rank);
    std::transform(padded.begin(), padded.end(), result.begin(), result.begin(),
                   [](int axis, int so_far) { return std::max(axis, so_far); });
  }
  return result;
}

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}

// The element of an operand a flat index falls on once that operand broadcasts along its unit axes.
std::vector<size_t> AxisStrides(const std::vector<int> &padded) {
  std::vector<size_t> strides(padded.size(), 1);
  // Counted down from the length rather than from size() - 1, which wraps for an empty shape.
  for (size_t i = strides.size(); i > 1; --i) {
    strides[i - 2] = strides[i - 1] * static_cast<size_t>(padded[i - 1]);
  }
  return strides;
}
}  // namespace

class TestDSP_Greater : public DSPCommonTest {
 public:
  // One comparison case: the two operands, their shapes, and the verdicts as the device writes them.
  void RunGreaterCase(TypeId in_dtype, const std::vector<int> &shape0, const std::vector<int> &shape1) {
    InitDSPRuntime();
    const auto out_shape = BroadcastShape(shape0, shape1);
    const size_t n = ElementsOf(out_shape);

    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Greater;

    auto *input0 = new lite::Tensor(in_dtype, shape0, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *input1 = new lite::Tensor(in_dtype, shape1, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
    // The left operand counts up, the right one cycles, so both verdicts show up along every axis. Each operand
    // is filled with its own element count, not that of the result it broadcast into.
    const size_t n0 = ElementsOf(shape0);
    const size_t n1 = ElementsOf(shape1);
    for (size_t i = 0; i < n0; ++i) {
      StoreInput(input0->MutableData(), i, in_dtype, static_cast<double>(i % kInputValueModulus));
    }
    for (size_t i = 0; i < n1; ++i) {
      StoreInput(input1->MutableData(), i, in_dtype, static_cast<double>((i % kCycleSlots) * kCycleStride));
    }
    inputs.push_back(input0);
    inputs.push_back(input1);

    auto *output = new lite::Tensor(kNumberTypeBool, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    outputs.push_back(output);
    std::vector<int8_t> ref(n, kIsFalse);
    // Filled with the sentinel rather than 1: a partial write used to look correct wherever the
    // reference happened to be true.
    std::memset(output->MutableData(), kUnwritten, n * sizeof(int8_t));

    // The reference reads the two operands the way the device does: aligned to the wider rank, with the unit
    // axes of each operand walked over rather than indexed.
    const size_t rank = std::max(shape0.size(), shape1.size());
    const auto padded0 = PadLeft(shape0, rank);
    const auto padded1 = PadLeft(shape1, rank);
    const auto strides0 = AxisStrides(padded0);
    const auto strides1 = AxisStrides(padded1);
    const auto result_strides = AxisStrides(out_shape);
    for (size_t flat = 0; flat < n; ++flat) {
      const auto i0 = FlattenedAxisIndex(flat, padded0, strides0, result_strides);
      const auto i1 = FlattenedAxisIndex(flat, padded1, strides1, result_strides);
      ref[flat] = LoadAsDouble(input0->MutableData(), i0, in_dtype) > LoadAsDouble(input1->MutableData(), i1, in_dtype)
                    ? kIsTrue
                    : kIsFalse;
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Greater};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *got = reinterpret_cast<const int8_t *>(output->MutableData());
    for (size_t i = 0; i < n; ++i) {
      ASSERT_EQ(got[i], ref[i]) << "greater verdict differs at element " << i;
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
  void ExpectNoKernel(TypeId in_dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    const std::vector<int> shape = {kLength};
    inputs.push_back(new lite::Tensor(in_dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(in_dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeBool, shape, mindspore::NHWC, lite::Category::CONST_TENSOR));
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Greater;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Greater};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);
    // No kernel was built, so nothing took the parameter over; LiteKernel would have freed it.
    free(param);
    param = nullptr;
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
  void ExpectRejected(TypeId in_dtype, TypeId in1_dtype, TypeId out_dtype, const std::vector<int> &shape0,
                      const std::vector<int> &shape1, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    inputs.push_back(new lite::Tensor(in_dtype, shape0, mindspore::NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(in1_dtype, shape1, mindspore::NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(out_dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR));
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Greater;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Greater};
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
  // The element of an operand a flat index of the result falls on. The coordinates come out of the result layout,
  // because that is what the flat index counts through; the operand's own strides say how far each coordinate
  // steps in its buffer, and an axis of length one is walked over rather than indexed.
  static size_t FlattenedAxisIndex(size_t flat, const std::vector<int> &padded, const std::vector<size_t> &own_strides,
                                   const std::vector<size_t> &result_strides) {
    size_t source = 0;
    size_t rest = flat;
    for (size_t axis = 0; axis < padded.size(); ++axis) {
      const size_t coordinate = rest / result_strides[axis];
      rest -= coordinate * result_strides[axis];
      if (padded[axis] != kBroadcastUnit) {
        source += coordinate * own_strides[axis];
      }
    }
    return source;
  }
};

TEST_F(TestDSP_Greater, Fp32) { RunGreaterCase(kNumberTypeFloat32, {kLength}, {kLength}); }
TEST_F(TestDSP_Greater, Fp16) { RunGreaterCase(kNumberTypeFloat16, {kLength}, {kLength}); }
TEST_F(TestDSP_Greater, Int16) { RunGreaterCase(kNumberTypeInt16, {kLength}, {kLength}); }
TEST_F(TestDSP_Greater, Int32) { RunGreaterCase(kNumberTypeInt32, {kLength}, {kLength}); }
TEST_F(TestDSP_Greater, BroadcastAlongUnitAxis) { RunGreaterCase(kNumberTypeFloat32, {4, 32}, {4, 1}); }
TEST_F(TestDSP_Greater, BroadcastMissingAxis) { RunGreaterCase(kNumberTypeFloat32, {2, 8}, {8}); }

// The widths only the FT78 image carries (int8/float64) are registered in the kernel and left untested
// here: an FT04 build has no kernel for them, and the coverage belongs to the FT78 board.

TEST_F(TestDSP_Greater, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
TEST_F(TestDSP_Greater, FloatVerdictIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, {kLength}, {kLength}, {kLength});
}
TEST_F(TestDSP_Greater, OperandsOfDifferentWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeBool, {kLength}, {kLength}, {kLength});
}
TEST_F(TestDSP_Greater, ConflictingAxesAreRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeBool, {4, 32}, {4, 16}, {4, 32});
}
TEST_F(TestDSP_Greater, VerdictShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeBool, {4, 32}, {4, 1}, {4, 1});
}
// The tallest shape the kernel carries is exercised as well as refused past, so that moving the ceiling by
// one axis either way is caught here rather than on the device.
TEST_F(TestDSP_Greater, RankAtDeviceParameterLimitRuns) {
  RunGreaterCase(kNumberTypeFloat32, std::vector<int>(kMaxRank, kTallAxis), std::vector<int>(kMaxRank, kTallAxis));
}
TEST_F(TestDSP_Greater, RankBeyondDeviceParameterIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeBool, std::vector<int>(kMaxRank + 1, 2),
                 std::vector<int>(kMaxRank + 1, 2), std::vector<int>(kMaxRank + 1, 2));
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
