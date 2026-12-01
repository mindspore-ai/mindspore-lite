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
constexpr int kBroadcastUnit = 1;
// The two forward operands are drawn from short cycles that are offset from each other, so which one is
// smaller changes from element to element and they are equal now and then.
constexpr size_t kOperandCycle = 7;
constexpr size_t kX1ValueOffset = 2;
constexpr size_t kX2ValueFactor = 3;
// The incoming gradient runs over its own cycle so that no element contributes nothing.
constexpr size_t kGradCycle = 4;
constexpr size_t kGradValueOffset = 1;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-3f;
// What the two gradients hold before the kernel takes them over: the residue of a previous node, far outside
// any value these cases produce, so a gradient added to it instead of replacing it cannot pass.
constexpr double kStaleGradient = 1024.0;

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
  // A shape a case says nothing about is the one its operand asks for: the gradient of an operand has that
  // operand's shape, and the gradient is taken across what the two operands broadcast to. Left to a single
  // default here, a case that moves x1 to {4,8} would quietly break dx1 as well, and the refusal it asserts
  // would stand for the wrong reason -- a kernel that lost its broadcast check entirely would still pass.
  // A case that means to break one of these switches its tracker off and names the shape itself.
  bool dy_tracks_result = true;
  bool dx1_tracks_x1 = true;
  bool dx2_tracks_x2 = true;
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
      ADD_FAILURE() << "minimum_grad test: no value was stored for dtype " << static_cast<int>(t) << ".";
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
      ADD_FAILURE() << "minimum_grad test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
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

// The case with what it left out filled in, so that only the contract it means to break is left broken.
RejectionCase Resolve(RejectionCase described) {
  if (described.dy_tracks_result) {
    described.dy_shape = BroadcastShape(described.x1_shape, described.x2_shape);
  }
  if (described.dx1_tracks_x1) {
    described.dx1_shape = described.x1_shape;
  }
  if (described.dx2_tracks_x2) {
    described.dx2_shape = described.x2_shape;
  }
  return described;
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

class TestDSP_MinimumGrad : public DSPCommonTest {
 public:
  // Every element of one gradient buffer against the value it accumulated. Summing several contributions is
  // where the rounding of a half lands, so the bound grows with the value rather than staying absolute.
  static void ExpectGradientClose(lite::Tensor *dx, const std::vector<double> &ref, TypeId dtype, const char *name) {
    const float abs_tol = (dtype == kNumberTypeFloat16) ? kFp16ErrBound : kFp32ErrBound;
    for (size_t i = 0; i < ref.size(); ++i) {
      ASSERT_LE(std::fabs(LoadAsDouble(dx->MutableData(), i, dtype) - ref[i]),
                abs_tol * std::max(1.0, std::fabs(ref[i])))
        << "minimum_grad " << name << " differs at element " << i;
    }
  }

  // One case: the two forward operands and the incoming gradient, each in its own shape.
  void RunMinimumGradCase(TypeId dtype, const std::vector<int> &x1_shape, const std::vector<int> &x2_shape,
                          const std::vector<int> &dy_shape) {
    InitDSPRuntime();
    const auto result = BroadcastShape(x1_shape, x2_shape);
    const size_t n = ElementsOf(result);

    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_MinimumGrad;

    auto *x1 = new lite::Tensor(dtype, x1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *x2 = new lite::Tensor(dtype, x2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dy = new lite::Tensor(dtype, dy_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, x1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, x2->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    // x1 runs from kX1ValueOffset over one cycle, x2 walks the same cycle in another order scaled by
    // kX2ValueFactor, so which one is smaller changes from element to element and the two are equal now and
    // then. Each buffer is filled with its own length.
    for (size_t i = 0; i < ElementsOf(x1_shape); ++i) {
      StoreInput(x1->MutableData(), i, dtype, static_cast<double>(i % kOperandCycle) + kX1ValueOffset);
    }
    for (size_t i = 0; i < ElementsOf(x2_shape); ++i) {
      StoreInput(x2->MutableData(), i, dtype, static_cast<double>((i * kX2ValueFactor) % kOperandCycle));
    }
    for (size_t i = 0; i < ElementsOf(dy_shape); ++i) {
      StoreInput(dy->MutableData(), i, dtype, static_cast<double>(i % kGradCycle) + kGradValueOffset);
    }
    inputs.push_back(x1);
    inputs.push_back(x2);
    inputs.push_back(dy);

    auto *dx1 = new lite::Tensor(dtype, x1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dx2 = new lite::Tensor(dtype, x2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dx1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dx2->MallocData(allocator_));
    // The two gradients start as memory some earlier node left behind, set to a value no gradient of these
    // cases can reach. The kernel has to empty them before the device adds into them; zeroing them here would
    // be the kernel's step done by the test, and a kernel that stopped doing it would still pass.
    for (size_t i = 0; i < ElementsOf(x1_shape); ++i) {
      StoreInput(dx1->MutableData(), i, dtype, kStaleGradient);
    }
    for (size_t i = 0; i < ElementsOf(x2_shape); ++i) {
      StoreInput(dx2->MutableData(), i, dtype, kStaleGradient);
    }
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
      if (first < second) {
        ref1[i1] += grad;
      } else {
        ref2[i2] += grad;
      }
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MinimumGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // Summing several contributions is where the rounding of a half lands, so the bound grows with the value.
    ExpectGradientClose(dx1, ref1, dtype, "dx1");
    ExpectGradientClose(dx2, ref2, dtype, "dx2");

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

  // A dtype the device has no gradient-of-minimum kernel for: the operator is left to the CPU.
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
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MinimumGrad};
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

  // A key the registry does hold, met by tensors the kernel itself turns down. The case is completed before
  // the tensors are built, so that what it did not name follows the operands it belongs to.
  void ExpectRejected(const RejectionCase &case_left_open) {
    InitDSPRuntime();
    const RejectionCase described = Resolve(case_left_open);
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(described.x1_dtype, described.x1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(described.x2_dtype, described.x2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(described.dy_dtype, described.dy_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(described.x1_dtype, described.dx1_shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(described.x2_dtype, described.dx2_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_MinimumGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, described.x1_dtype, NHWC, schema::PrimitiveType_MinimumGrad};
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

  // Nothing in this kernel reads a tensor's format: a gradient folded in element by element keeps that order
  // whatever the layout is called, which is why it and the other elementwise kernels of this backend weigh
  // dtype and shape and stop there. Tensors that agree in both and disagree in format still have to be taken,
  // so that a format check added here, or written the wrong way round, meets a case that says so.
  void ExpectTakenDespiteFormats() {
    InitDSPRuntime();
    const std::vector<int> shape = {2, 3, 4, 5};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(kNumberTypeFloat32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(kNumberTypeFloat32, shape, mindspore::NCHW, lite::Category::CONST_TENSOR),
      new lite::Tensor(kNumberTypeFloat32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(kNumberTypeFloat32, shape, mindspore::NCHW, lite::Category::CONST_TENSOR),
      new lite::Tensor(kNumberTypeFloat32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_MinimumGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_MinimumGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Prepare(), lite::RET_OK);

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

TEST_F(TestDSP_MinimumGrad, Fp32) { RunMinimumGradCase(kNumberTypeFloat32, {kLength}, {kLength}, {kLength}); }
TEST_F(TestDSP_MinimumGrad, Fp16) { RunMinimumGradCase(kNumberTypeFloat16, {kLength}, {kLength}, {kLength}); }
// One operand is a row that repeats along the columns, so its gradient is the sum of several results.
TEST_F(TestDSP_MinimumGrad, SecondOperandBroadcast) { RunMinimumGradCase(kNumberTypeFloat32, {4, 8}, {4, 1}, {4, 8}); }
TEST_F(TestDSP_MinimumGrad, FirstOperandBroadcast) {
  RunMinimumGradCase(kNumberTypeFloat32, {1}, {kLength}, {kLength});
}
TEST_F(TestDSP_MinimumGrad, BothOperandsBroadcast) { RunMinimumGradCase(kNumberTypeFloat32, {1, 8}, {4, 1}, {4, 8}); }

TEST_F(TestDSP_MinimumGrad, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_MinimumGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_MinimumGrad, OperandWidthDiffersIsRejected) {
  RejectionCase described;
  described.x2_dtype = kNumberTypeInt32;
  ExpectRejected(described);
}
// Each gradient belongs to the operand it is taken of, so it cannot be handed back in another layout. The
// other gradient follows its own operand, which leaves the shape named here the only thing the case breaks.
TEST_F(TestDSP_MinimumGrad, FirstResultShapeDiffersIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 8};
  described.dx1_tracks_x1 = false;
  described.dx1_shape = {32};
  ExpectRejected(described);
}
TEST_F(TestDSP_MinimumGrad, SecondResultShapeDiffersIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 1};
  described.dx2_tracks_x2 = false;
  described.dx2_shape = {4};
  ExpectRejected(described);
}
TEST_F(TestDSP_MinimumGrad, GradientShapeIncompatibleIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 8};
  described.dy_tracks_result = false;
  described.dy_shape = {4, 7};
  ExpectRejected(described);
}
// The gradient is read across the whole result, so a narrower one is left to the CPU rather than guessed at.
TEST_F(TestDSP_MinimumGrad, GradientShapeDiffersIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 8};
  described.dy_tracks_result = false;
  described.dy_shape = {8};
  ExpectRejected(described);
}
// Neither operand repeats along the axis where they disagree, so there is no result to take a
// gradient across, and the pair stays on the CPU, which already refuses it.
TEST_F(TestDSP_MinimumGrad, OperandsNotBroadcastableIsRejected) {
  RejectionCase described;
  described.x1_shape = {4, 8};
  described.x2_shape = {4, 3};
  ExpectRejected(described);
}
TEST_F(TestDSP_MinimumGrad, RankBeyondDeviceParameterIsRejected) {
  RejectionCase described;
  const auto deeper = BeyondDeviceRank();
  described.x1_shape = deeper;
  described.x2_shape = deeper;
  ExpectRejected(described);
}
// The layout is not part of what this kernel asks of its tensors, so a mix of them is no reason to refuse.
TEST_F(TestDSP_MinimumGrad, FormatsAreNotPartOfTheContract) { ExpectTakenDespiteFormats(); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
