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
// A params whose three axes are all different lengths, so a coordinate read off the wrong axis lands on a
// different element than the one asked for.
constexpr int kFirst = 4;
constexpr int kSecond = 3;
constexpr int kThird = 2;
constexpr int kTuples = 2;
// The highest rank the kernel carries to the device, mirrored from the kernel file it pins, and a coordinate
// the params has no room for on the low side.
constexpr size_t kMaxRank = 8;
constexpr int32_t kNegativeCoordinate = -1;
constexpr size_t kParamsRank = 3;
// The axis of the indices that holds a coordinate rather than a position in the result.
constexpr size_t kCoordinateAxis = 1;
// The first coordinate of the first tuple, which is where a rejection case puts its offending value.
constexpr size_t kFirstCoordinate = 0;
// Complex64 keeps its two halves apart in memory, and the imaginary one carries an offset so a device that
// moved the halves over would not pass on the real part alone.
constexpr size_t kComplexComponents = 2;
constexpr int kImaginaryOffset = 1024;
constexpr size_t kBytesOfShort = sizeof(int16_t);
constexpr size_t kBytesOfWide = sizeof(int32_t);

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

// The shape the gather produces: the axes the tuples are laid out over, then what is left of the params
// below the axes a tuple names.
std::vector<int> ExpectedShape(const std::vector<int> &params_shape, const std::vector<int> &indices_shape) {
  // Coordinates naming more axes than the params has produce no shape at all; the clamp keeps this helper
  // total for the case that checks the kernel turns such a pair down.
  const size_t depth =
    std::min(static_cast<size_t>(indices_shape[indices_shape.size() - kCoordinateAxis]), params_shape.size());
  std::vector<int> out;
  out.insert(out.end(), indices_shape.begin(), indices_shape.end() - kCoordinateAxis);
  out.insert(out.end(), params_shape.begin() + depth, params_shape.end());
  return out;
}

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
      ADD_FAILURE() << "gather_nd test: unsupported dtype " << static_cast<int>(t);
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

// The element of the params an output slot copies from: the leading axes of the slot name one tuple, the
// tuple's coordinates name one position along each axis a tuple reaches, and the axes left over of the slot
// walk the slice below that position.
size_t SourceOf(size_t flat, const std::vector<int> &out_shape, const std::vector<int> &params_shape,
                const std::vector<int> &indices_shape, const int32_t *index_data) {
  const size_t depth = static_cast<size_t>(indices_shape[indices_shape.size() - kCoordinateAxis]);
  const size_t tuple_rank = indices_shape.size() - kCoordinateAxis;
  const auto out_strides = RowMajorStrides(out_shape);
  const auto params_strides = RowMajorStrides(params_shape);
  const auto tuple_shape = std::vector<int>(indices_shape.begin(), indices_shape.end() - kCoordinateAxis);
  const auto tuple_strides = RowMajorStrides(tuple_shape);
  size_t params_flat = 0;
  size_t tuple = 0;
  for (size_t k = 0; k < out_shape.size(); ++k) {
    const size_t coord = (flat / out_strides[k]) % static_cast<size_t>(out_shape[k]);
    if (k < tuple_rank) {
      tuple += coord * tuple_strides[k];
    } else {
      params_flat += coord * params_strides[depth + (k - tuple_rank)];
    }
  }
  for (size_t axis = 0; axis < depth; ++axis) {
    params_flat += static_cast<size_t>(index_data[depth * tuple + axis]) * params_strides[axis];
  }
  return params_flat;
}

OpParameter *CreateParam() {
  auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_GatherNd;
  return param;
}
}  // namespace

class TestDSP_GatherNd : public DSPCommonTest {
 public:
  // One case: params over a shape, index tuples over another, and the slices the tuples name.
  void RunGatherNdCase(TypeId dtype, const std::vector<int> &params_shape, const std::vector<int> &indices_shape) {
    InitDSPRuntime();
    const size_t depth = static_cast<size_t>(indices_shape[indices_shape.size() - kCoordinateAxis]);
    const auto out_shape = ExpectedShape(params_shape, indices_shape);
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
    // Each coordinate stays inside the axis it names, and the axes step through the tuples at different
    // rates so no two tuples pick the same slice twice.
    for (size_t i = 0; i < ElementsOf(indices_shape); ++i) {
      index_data[i] = static_cast<int32_t>((i / depth) % static_cast<size_t>(params_shape[i % depth]));
    }
    inputs.push_back(indices);

    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    outputs.push_back(output);

    for (size_t i = 0; i < ElementsOf(params_shape); ++i) {
      StoreElement(params->MutableData(), i, i, dtype);
    }
    // No slot starts out holding what the reference expects, so one the device never wrote fails rather
    // than passing on stale memory.
    for (size_t i = 0; i < count; ++i) {
      StoreElement(output->MutableData(), i, kImaginaryOffset, dtype);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_GatherNd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < count; ++i) {
      const size_t source = SourceOf(i, out_shape, params_shape, indices_shape, index_data);
      ASSERT_TRUE(MatchesElement(output->MutableData(), i, source, dtype))
        << "gather_nd slot " << i << " holds the element " << source
        << " of the params (dtype=" << static_cast<int>(dtype) << ")";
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
                      TypeId indices_dtype) {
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
    inputs.push_back(indices);
    auto *output = new lite::Tensor(dtype, ExpectedShape(params_shape, indices_shape), mindspore::NHWC,
                                    lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_GatherNd};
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

  // A coordinate that names a position the params has no room for. The shapes are all well formed, so a
  // kernel is built and it is the run that has to turn the graph down, rather than let the device walk past
  // the operand with nothing coming back to the host.
  void ExpectRunRejected(const std::vector<int> &params_shape, const std::vector<int> &indices_shape, int32_t value) {
    InitDSPRuntime();
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *params = new lite::Tensor(kNumberTypeFloat32, params_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, params->MallocData(allocator_));
    inputs.push_back(params);
    auto *indices = new lite::Tensor(kNumberTypeInt32, indices_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    auto *index_data = reinterpret_cast<int32_t *>(indices->MutableData());
    const size_t depth = static_cast<size_t>(indices_shape[indices_shape.size() - kCoordinateAxis]);
    for (size_t i = 0; i < ElementsOf(indices_shape); ++i) {
      const size_t bound = static_cast<size_t>(params_shape[i % depth]);
      index_data[i] = i == kFirstCoordinate ? value : static_cast<int32_t>((i / depth) % bound);
    }
    inputs.push_back(indices);
    auto *output = new lite::Tensor(kNumberTypeFloat32, ExpectedShape(params_shape, indices_shape), mindspore::NHWC,
                                    lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_GatherNd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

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

TEST_F(TestDSP_GatherNd, Fp32) { RunGatherNdCase(kNumberTypeFloat32, {kFirst, kSecond, kThird}, {kTuples, kSecond}); }
TEST_F(TestDSP_GatherNd, Fp16) { RunGatherNdCase(kNumberTypeFloat16, {kFirst, kSecond, kThird}, {kTuples, kSecond}); }
TEST_F(TestDSP_GatherNd, Int16) { RunGatherNdCase(kNumberTypeInt16, {kFirst, kSecond, kThird}, {kTuples, kSecond}); }
TEST_F(TestDSP_GatherNd, Int32) { RunGatherNdCase(kNumberTypeInt32, {kFirst, kSecond, kThird}, {kTuples, kSecond}); }
TEST_F(TestDSP_GatherNd, C64) { RunGatherNdCase(kNumberTypeComplex64, {kFirst, kSecond, kThird}, {kTuples, kSecond}); }
// A coordinate naming one axis leaves the whole slice below it in the result.
TEST_F(TestDSP_GatherNd, OneAxisPerTuple) {
  RunGatherNdCase(kNumberTypeFloat32, {kFirst, kSecond, kThird}, {kTuples, 1});
}
// A coordinate naming every axis of the params gathers single elements.
TEST_F(TestDSP_GatherNd, WholeShapePerTuple) {
  RunGatherNdCase(kNumberTypeFloat32, {kFirst, kSecond, kThird}, {kTuples, static_cast<int>(kParamsRank)});
}

// The widths only the FT78 image carries (int8/float64/complex128) are registered in the kernel and left untested
// here: an FT04 build has no kernel for them, and the coverage belongs to the FT78 board.

TEST_F(TestDSP_GatherNd, IndicesOfAnotherWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kFirst, kSecond, kThird}, {kTuples, kSecond}, kNumberTypeFloat32);
}
TEST_F(TestDSP_GatherNd, CoordinateCountBeyondTheOperandIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kFirst, kSecond}, {kTuples, kSecond + 1}, kNumberTypeInt32);
}
// The shapes line up, so the kernel is built; the coordinate value is what the run refuses.
TEST_F(TestDSP_GatherNd, CoordinateValueIsRefusedAtRun) {
  ExpectRunRejected({kFirst, kSecond, kThird}, {kTuples, kSecond}, static_cast<int32_t>(kFirst));
}
// A coordinate below the front of an axis is the same mistake on the other side, which the CPU kernel folds
// back into the axis and this kernel turns away at the run.
TEST_F(TestDSP_GatherNd, NegativeCoordinateIsRefusedAtRun) {
  ExpectRunRejected({kFirst, kSecond, kThird}, {kTuples, kSecond}, kNegativeCoordinate);
}
// Both operands stay inside the ceiling the kernel carries; it is the shape they produce that steps past it,
// since a gather stacks the axes the indices leave behind onto the axes below the coordinate.
TEST_F(TestDSP_GatherNd, ResultRankBeyondDeviceParameterIsRejected) {
  std::vector<int> params_shape(kMaxRank, kTuples);
  std::vector<int> indices_shape(kMaxRank - 1, kTuples);
  indices_shape.push_back(kCoordinateAxis);
  ExpectRejected(kNumberTypeFloat32, params_shape, indices_shape, kNumberTypeInt32);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
