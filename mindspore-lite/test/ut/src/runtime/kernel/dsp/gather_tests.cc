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
constexpr int kRows = 4;
constexpr int kCols = 8;
constexpr int kPicks = 5;
constexpr int kPlanes = 3;
// The axis a one-axis gather runs along, written out so the cases say which end of the operand they pick.
constexpr int kAxisFirst = 0;
constexpr int kAxisLast = -1;
// An index the CPU kernel would fold back into the axis, and an axis counted past the front of the operand.
constexpr int kNegativeIndex = -1;
constexpr int kAxisBelowTheOperand = -kRows - 3;
// Complex64 keeps its halves apart, and the imaginary one carries an offset so a device that mixed the two
// halves over would not pass on the real part alone.
constexpr size_t kComplexComponents = 2;
constexpr int kImaginaryOffset = 1024;
constexpr size_t kBytesOfShort = sizeof(int16_t);
constexpr size_t kBytesOfWide = sizeof(int32_t);

// The bytes one element of the width occupies, which is what a gathered record moves whole.
size_t ElementBytes(TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
    case kNumberTypeInt16:
      return kBytesOfShort;
    case kNumberTypeComplex64:
      return kComplexComponents * kBytesOfWide;
    default:
      return kBytesOfWide;
  }
}
// Row-major strides, which is how both the device and the reference below read a shape.
std::vector<size_t> RowMajorStrides(const std::vector<int> &shape) {
  std::vector<size_t> strides(shape.size(), 1);
  // Counted down from the length rather than from size() - 1, which wraps for an empty shape.
  for (size_t i = strides.size(); i > 1; --i) {
    strides[i - 2] = strides[i - 1] * static_cast<size_t>(shape[i - 1]);
  }
  return strides;
}

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}

// The element of the operand written to a slot: a gather copies records whole, so a slot that names its
// source element is enough to check every width, including the two halves of a complex one.
void StoreElement(void *buf, size_t slot, size_t source, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[slot] = Fp32ToFp16(static_cast<float>(source));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[slot] = static_cast<float>(source);
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(buf)[slot] = static_cast<int16_t>(source);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[slot] = static_cast<int32_t>(source);
      break;
    case kNumberTypeComplex64:
      reinterpret_cast<float *>(buf)[kComplexComponents * slot] = static_cast<float>(source);
      reinterpret_cast<float *>(buf)[kComplexComponents * slot + 1] = static_cast<float>(source + kImaginaryOffset);
      break;
    default:
      ADD_FAILURE() << "gather test: unsupported dtype " << static_cast<int>(t);
      break;
  }
}

bool MatchesElement(const void *buf, size_t slot, size_t source, TypeId t) {
  // Held as floats so the store below finds the alignment it assumes, whichever width is being compared.
  std::vector<float> want(kComplexComponents, 0.0F);
  StoreElement(want.data(), 0, source, t);
  const auto width = ElementBytes(t);
  return std::memcmp(static_cast<const uint8_t *>(buf) + width * slot, want.data(), width) == 0;
}

// The element of params an output slot copies from: the axes above the gather pass through, the block the
// indices were spliced into names one entry of the index buffer, and the axes below it follow.
size_t SourceOf(size_t flat, const std::vector<int> &out_shape, const std::vector<int> &params_shape,
                const std::vector<int> &indices_shape, size_t axis, const int32_t *index_data) {
  const auto out_strides = RowMajorStrides(out_shape);
  const auto params_strides = RowMajorStrides(params_shape);
  const auto indices_strides = RowMajorStrides(indices_shape);
  size_t params_flat = 0;
  size_t tuple = 0;
  for (size_t k = 0; k < out_shape.size(); ++k) {
    const size_t coord = (flat / out_strides[k]) % static_cast<size_t>(out_shape[k]);
    if (k < axis) {
      params_flat += coord * params_strides[k];
    } else if (k < axis + indices_shape.size()) {
      tuple += coord * indices_strides[k - axis];
    } else {
      params_flat += coord * params_strides[k - indices_shape.size() + 1];
    }
  }
  return params_flat + static_cast<size_t>(index_data[tuple]) * params_strides[axis];
}

OpParameter *CreateParam() {
  auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_Gather;
  return param;
}

// The shape a gather along this axis produces, spelled out the way the device and the CPU kernel do.
std::vector<int> ExpectedShape(const std::vector<int> &params_shape, const std::vector<int> &indices_shape,
                               size_t axis) {
  std::vector<int> out;
  out.insert(out.end(), params_shape.begin(), params_shape.begin() + axis);
  out.insert(out.end(), indices_shape.begin(), indices_shape.end());
  out.insert(out.end(), params_shape.begin() + axis + 1, params_shape.end());
  return out;
}
}  // namespace

class TestDSP_Gather : public DSPCommonTest {
 public:
  // One case: params over a shape, indices over another, and the slices the axis they gather along picks.
  void RunGatherCase(TypeId dtype, const std::vector<int> &params_shape, const std::vector<int> &indices_shape,
                     int given_axis) {
    InitDSPRuntime();
    const int rank = static_cast<int>(params_shape.size());
    const size_t axis = given_axis < 0 ? static_cast<size_t>(given_axis + rank) : static_cast<size_t>(given_axis);
    const auto out_shape = ExpectedShape(params_shape, indices_shape, axis);
    const size_t count = ElementsOf(out_shape);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *params = new lite::Tensor(dtype, params_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, params->MallocData(allocator_));
    ASSERT_NE(params->MutableData(), nullptr);
    inputs.push_back(params);

    auto *indices = new lite::Tensor(kNumberTypeInt32, indices_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    ASSERT_NE(indices->MutableData(), nullptr);
    auto *index_data = reinterpret_cast<int32_t *>(indices->MutableData());
    for (size_t i = 0; i < ElementsOf(indices_shape); ++i) {
      index_data[i] = static_cast<int32_t>(i % params_shape[axis]);
    }
    inputs.push_back(indices);

    auto *axis_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
    *reinterpret_cast<int32_t *>(axis_tensor->MutableData()) = given_axis;
    inputs.push_back(axis_tensor);

    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    outputs.push_back(output);

    for (size_t i = 0; i < ElementsOf(params_shape); ++i) {
      StoreElement(params->MutableData(), i, i, dtype);
    }
    // No element of the output starts out holding what the reference expects, so a slot the device never
    // wrote fails rather than passing on stale memory.
    for (size_t i = 0; i < count; ++i) {
      StoreElement(output->MutableData(), i, kImaginaryOffset, dtype);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Gather};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < count; ++i) {
      const size_t source = SourceOf(i, out_shape, params_shape, indices_shape, axis, index_data);
      ASSERT_TRUE(MatchesElement(output->MutableData(), i, source, dtype))
        << "gather slot " << i << " holds the slice of element " << source << " (dtype=" << static_cast<int>(dtype)
        << " axis=" << given_axis << ")";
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

  // A contract the kernel has to turn down. The tensors are otherwise well formed, so a kernel that comes
  // back at all would run the device over an operand it reads wrongly.
  void ExpectRejected(TypeId dtype, const std::vector<int> &params_shape, const std::vector<int> &indices_shape,
                      TypeId indices_dtype, int given_axis, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *params = new lite::Tensor(dtype, params_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, params->MallocData(allocator_));
    inputs.push_back(params);
    auto *indices = new lite::Tensor(indices_dtype, indices_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    auto *index_data = reinterpret_cast<int32_t *>(indices->MutableData());
    // The entries stay inside the axis the gather reads, whatever axis the case names, so only the contract
    // under test can turn the kernel down. An axis past either end of the rank is clamped back into it.
    const int rank = static_cast<int>(params_shape.size());
    int normalized = given_axis < 0 ? given_axis + rank : given_axis;
    normalized = std::max(0, std::min(normalized, rank - 1));
    const int bound = params_shape[static_cast<size_t>(normalized)];
    for (size_t i = 0; i < ElementsOf(indices_shape); ++i) {
      index_data[i] = static_cast<int32_t>(i % bound);
    }
    inputs.push_back(indices);
    auto *axis_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
    *reinterpret_cast<int32_t *>(axis_tensor->MutableData()) = given_axis;
    inputs.push_back(axis_tensor);
    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Gather};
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

  // A well formed gather whose index entries hold the values the case names. The shapes say nothing the
  // kernel cannot carry, so it is the values that decide whether the device is let near the operand: an
  // entry outside the axis the gather reads would have it walk past the tensor with no error coming back.
  void ExpectRunRejectedWithIndices(const std::vector<int32_t> &values) {
    InitDSPRuntime();
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    const std::vector<int> params_shape = {kRows, kCols};
    const std::vector<int> indices_shape = {static_cast<int>(values.size())};
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *params = new lite::Tensor(kNumberTypeFloat32, params_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, params->MallocData(allocator_));
    inputs.push_back(params);
    auto *indices = new lite::Tensor(kNumberTypeInt32, indices_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::copy(values.begin(), values.end(), reinterpret_cast<int32_t *>(indices->MutableData()));
    inputs.push_back(indices);
    auto *axis_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
    *reinterpret_cast<int32_t *>(axis_tensor->MutableData()) = kAxisLast;
    inputs.push_back(axis_tensor);
    auto *output =
      new lite::Tensor(kNumberTypeFloat32, ExpectedShape(params_shape, indices_shape, params_shape.size() - 1),
                       mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Gather};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_NE(kernel->Run(), lite::RET_OK);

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

TEST_F(TestDSP_Gather, Fp32) { RunGatherCase(kNumberTypeFloat32, {kRows, kCols}, {kPicks}, kAxisLast); }
TEST_F(TestDSP_Gather, Fp16) { RunGatherCase(kNumberTypeFloat16, {kRows, kCols}, {kPicks}, kAxisLast); }
TEST_F(TestDSP_Gather, Int16) { RunGatherCase(kNumberTypeInt16, {kRows, kCols}, {kPicks}, kAxisLast); }
TEST_F(TestDSP_Gather, Int32) { RunGatherCase(kNumberTypeInt32, {kRows, kCols}, {kPicks}, kAxisLast); }
TEST_F(TestDSP_Gather, C64) { RunGatherCase(kNumberTypeComplex64, {kRows, kCols}, {kPicks}, kAxisLast); }
// The first axis splices the indices in front of the params axes rather than behind them.
TEST_F(TestDSP_Gather, AxisFirst) { RunGatherCase(kNumberTypeFloat32, {kRows, kCols}, {kPicks}, kAxisFirst); }
// An axis in the middle of a three-axis operand leaves axes on both sides of the spliced block.
TEST_F(TestDSP_Gather, AxisMiddle) { RunGatherCase(kNumberTypeFloat32, {kRows, kPlanes, kCols}, {kPicks}, 1); }
// Indices of a shape of their own turn one entry into a block of gathered slices.
TEST_F(TestDSP_Gather, IndicesAreABlock) { RunGatherCase(kNumberTypeFloat32, {kRows, kCols}, {2, kPicks}, kAxisLast); }
// A block of indices spliced into a middle axis keeps axes on both sides of it, which is the combination the
// first two geometry cases only reach one at a time.
TEST_F(TestDSP_Gather, BlockOfIndicesInAMiddleAxis) {
  RunGatherCase(kNumberTypeFloat32, {kRows, kPlanes, kCols}, {2, kPicks}, 1);
}

// The widths only the FT78 image carries (int8/float64/complex128) are registered in the kernel and left untested
// here: an FT04 build has no kernel for them, and the coverage belongs to the FT78 board.

TEST_F(TestDSP_Gather, IndicesOfAnotherWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kRows, kCols}, {kPicks}, kNumberTypeFloat32, kAxisLast, {kRows, kPicks});
}
TEST_F(TestDSP_Gather, AxisBeyondTheOperandIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kRows, kCols}, {kPicks}, kNumberTypeInt32, kRows, {kPicks, kCols});
}
TEST_F(TestDSP_Gather, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kRows, kCols}, {kPicks}, kNumberTypeInt32, kAxisLast, {kRows, kCols});
}

// An index past the axis the gather reads never reaches the device, which would walk out of the operand with
// nothing coming back to say so. The CPU kernel folds a negative index into the axis and pads an index that
// still lands outside it with zeros; this kernel turns both away, which is the divergence these cases pin.
TEST_F(TestDSP_Gather, IndexOutOfRangeIsRejected) { ExpectRunRejectedWithIndices(std::vector<int32_t>(kPicks, kCols)); }
TEST_F(TestDSP_Gather, NegativeIndexIsRejected) { ExpectRunRejectedWithIndices({kNegativeIndex}); }
TEST_F(TestDSP_Gather, IndexBelowTheAxisIsRejected) { ExpectRunRejectedWithIndices({kNegativeIndex - kCols}); }
// An axis counted past the front of the operand is the same mistake on the other side, and the kernel has to
// see it before it hands the device a shape it cannot read.
TEST_F(TestDSP_Gather, AxisBelowTheOperandIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kRows, kCols}, {kPicks}, kNumberTypeInt32, kAxisBelowTheOperand, {kPicks, kCols});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
