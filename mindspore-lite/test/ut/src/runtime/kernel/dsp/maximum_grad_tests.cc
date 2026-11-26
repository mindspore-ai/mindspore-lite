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
#include <cassert>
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
constexpr int kBroadcastUnit = 1;

// The tensors a rejected case puts in front of the kernel. Five of these would otherwise be arguments of
// one and the same type, and a call that places them by position can transpose two of them without the
// compiler noticing. C++17 has no designated initializers, so a case names what it changes.
struct RejectionCase {
  TypeId x1_dtype = kNumberTypeFloat32;
  TypeId x2_dtype = kNumberTypeFloat32;
  TypeId dy_dtype = kNumberTypeFloat32;
  std::vector<int> x1_shape = {kLength};
  std::vector<int> x2_shape = {kLength};
  std::vector<int> dy_shape = {kLength};
  std::vector<int> dx1_shape = {kLength};
  std::vector<int> dx2_shape = {kLength};
};

// One axis deeper than the rank the device parameter block describes, so the case follows kMaxRank
// rather than hoping the literal here and the constant in the kernel stay equal.
std::vector<int> BeyondDeviceRank() { return std::vector<int>(kMaxRank + 1, 2); }

double LoadAsDouble(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    default:
      assert(false && "maximum_grad test: unsupported dtype");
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
      assert(false && "maximum_grad test: unsupported dtype");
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

class TestDSP_MaximumGrad : public DSPCommonTest {
 public:
  // One case: the two forward operands and the incoming gradient, each in its own shape.
  void RunMaximumGradCase(TypeId dtype, const std::vector<int> &x1_shape, const std::vector<int> &x2_shape,
                          const std::vector<int> &dy_shape) {
    InitDSPRuntime();
    const auto result = BroadcastShape(x1_shape, x2_shape);
    const size_t n = ElementsOf(result);

    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_MaximumGrad;

    auto *x1 = new lite::Tensor(dtype, x1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *x2 = new lite::Tensor(dtype, x2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dy = new lite::Tensor(dtype, dy_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, x1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, x2->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    // x1 runs one to seven, x2 cycles over the same values in another order, so which one is larger changes
    // from element to element and the two are equal now and then. Each buffer is filled with its own length.
    for (size_t i = 0; i < ElementsOf(x1_shape); ++i) {
      StoreInput(x1->MutableData(), i, dtype, static_cast<double>(i % 7) + 2);
    }
    for (size_t i = 0; i < ElementsOf(x2_shape); ++i) {
      StoreInput(x2->MutableData(), i, dtype, static_cast<double>((i * 3) % 7));
    }
    for (size_t i = 0; i < ElementsOf(dy_shape); ++i) {
      StoreInput(dy->MutableData(), i, dtype, static_cast<double>(i % 4) + 1);
    }
    inputs.push_back(x1);
    inputs.push_back(x2);
    inputs.push_back(dy);

    auto *dx1 = new lite::Tensor(dtype, x1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dx2 = new lite::Tensor(dtype, x2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dx1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dx2->MallocData(allocator_));
    // A gradient that arrives at an element twice has to be added there, so both start empty.
    std::memset(dx1->MutableData(), 0, ElementsOf(x1_shape) * lite::DataTypeSize(dtype));
    std::memset(dx2->MutableData(), 0, ElementsOf(x2_shape) * lite::DataTypeSize(dtype));
    outputs.push_back(dx1);
    outputs.push_back(dx2);
    std::vector<double> ref1(ElementsOf(x1_shape), 0.0);
    std::vector<double> ref2(ElementsOf(x2_shape), 0.0);

    const size_t rank = result.size();
    const auto padded1 = PadLeft(x1_shape, rank);
    const auto padded2 = PadLeft(x2_shape, rank);
    const auto strides1 = AxisStrides(padded1);
    const auto strides2 = AxisStrides(padded2);
    const auto result_strides = AxisStrides(result);
    for (size_t flat = 0; flat < n; ++flat) {
      const auto i1 = FlattenedAxisIndex(flat, padded1, strides1, result_strides);
      const auto i2 = FlattenedAxisIndex(flat, padded2, strides2, result_strides);
      const auto first = LoadAsDouble(x1->MutableData(), i1, dtype);
      const auto second = LoadAsDouble(x2->MutableData(), i2, dtype);
      // The kernel only takes a gradient that already covers the result, so it is read at the same index.
      const auto grad = LoadAsDouble(dy->MutableData(), flat, dtype);
      // Where the two agree the device sends the gradient to the second operand, which is what the tie does here.
      if (first > second) {
        ref1[i1] += grad;
      } else {
        ref2[i2] += grad;
      }
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MaximumGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // Summing several contributions is where the rounding of a half lands, so the bound grows with the value.
    const double abs_tol = (dtype == kNumberTypeFloat16) ? 5e-3 : 1e-4;
    for (size_t i = 0; i < ref1.size(); ++i) {
      ASSERT_LE(std::fabs(LoadAsDouble(dx1->MutableData(), i, dtype) - ref1[i]),
                abs_tol * std::max(1.0, std::fabs(ref1[i])))
        << "maximum_grad dx1 differs at element " << i;
    }
    for (size_t i = 0; i < ref2.size(); ++i) {
      ASSERT_LE(std::fabs(LoadAsDouble(dx2->MutableData(), i, dtype) - ref2[i]),
                abs_tol * std::max(1.0, std::fabs(ref2[i])))
        << "maximum_grad dx2 differs at element " << i;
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

  // A dtype the device has no gradient-of-maximum kernel for: the operator is left to the CPU.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MaximumGrad};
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
  void ExpectRejected(const RejectionCase &described) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(described.x1_dtype, described.x1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(described.x2_dtype, described.x2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(described.dy_dtype, described.dy_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(described.x1_dtype, described.dx1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(described.x2_dtype, described.dx2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_MaximumGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, described.x1_dtype, NHWC, schema::PrimitiveType_MaximumGrad};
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

TEST_F(TestDSP_MaximumGrad, Fp32) { RunMaximumGradCase(kNumberTypeFloat32, {kLength}, {kLength}, {kLength}); }
TEST_F(TestDSP_MaximumGrad, Fp16) { RunMaximumGradCase(kNumberTypeFloat16, {kLength}, {kLength}, {kLength}); }
// One operand is a row that repeats along the columns, so its gradient is the sum of several results.
TEST_F(TestDSP_MaximumGrad, SecondOperandBroadcast) { RunMaximumGradCase(kNumberTypeFloat32, {4, 8}, {4, 1}, {4, 8}); }
TEST_F(TestDSP_MaximumGrad, FirstOperandBroadcast) {
  RunMaximumGradCase(kNumberTypeFloat32, {1}, {kLength}, {kLength});
}
TEST_F(TestDSP_MaximumGrad, BothOperandsBroadcast) { RunMaximumGradCase(kNumberTypeFloat32, {1, 8}, {4, 1}, {4, 8}); }

TEST_F(TestDSP_MaximumGrad, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_MaximumGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_MaximumGrad, OperandWidthDiffersIsRejected) {
  RejectionCase described;
  described.x2_dtype = kNumberTypeInt32;
  ExpectRejected(described);
}
// Each gradient belongs to the operand it is taken of, so it cannot be handed back in another layout.
TEST_F(TestDSP_MaximumGrad, FirstResultShapeDiffersIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 8};
  described.dy_shape = {4, 8};
  described.dx1_shape = {32};
  ExpectRejected(described);
}
TEST_F(TestDSP_MaximumGrad, SecondResultShapeDiffersIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 1};
  described.dy_shape = {4, 8};
  described.dx2_shape = {4};
  ExpectRejected(described);
}
TEST_F(TestDSP_MaximumGrad, GradientShapeIncompatibleIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 8};
  described.dy_shape = {4, 7};
  ExpectRejected(described);
}
// The gradient is read across the whole result, so a narrower one is left to the CPU rather than guessed at.
TEST_F(TestDSP_MaximumGrad, GradientShapeDiffersIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 8};
  described.dy_shape = {8};
  ExpectRejected(described);
}
// Neither operand repeats along the axis where they disagree, so there is no result to take a
// gradient across, and the pair stays on the CPU, which already refuses it.
TEST_F(TestDSP_MaximumGrad, OperandsNotBroadcastableIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 3};
  described.dy_shape = {4, 8};
  described.dx2_shape = {4, 3};
  ExpectRejected(described);
}
TEST_F(TestDSP_MaximumGrad, RankBeyondDeviceParameterIsRejected) {
  RejectionCase described;
  const auto deeper = BeyondDeviceRank();
  described.x1_shape = deeper;
  described.x2_shape = deeper;
  described.dy_shape = deeper;
  described.dx1_shape = deeper;
  described.dx2_shape = deeper;
  ExpectRejected(described);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
