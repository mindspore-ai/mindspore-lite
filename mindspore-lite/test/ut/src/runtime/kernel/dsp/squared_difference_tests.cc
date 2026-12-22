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
constexpr int kRows = 4;
constexpr int kCols = 8;
constexpr int kBroadcastRows = 1;
constexpr int kUnitExtent = 1;
constexpr int kTooDeepRank = 9;
constexpr int kDynamicDim = -1;
constexpr int kValueModulus = 17;
constexpr int kValueCenter = 8;
constexpr int kImagShift = 5;
constexpr int kOtherShift = 3;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr float kComplexErrBound = 1e-5f;

// Small integer values keep the squared differences inside the width of every dtype in the FT04 list.
float InputValue(int index) { return static_cast<float>((index % kValueModulus) - kValueCenter); }
float ImagValue(int index) { return static_cast<float>(((index + kImagShift) % kValueModulus) - kValueCenter); }

void StoreValue(lite::Tensor *tensor, int index, TypeId dtype, float value, float imag) {
  switch (dtype) {
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
      return;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
      return;
    case kNumberTypeComplex64: {
      auto *data = reinterpret_cast<float *>(tensor->MutableData());
      data[index * kComplexComponents] = value;
      data[index * kComplexComponents + kImagOffset] = imag;
      return;
    }
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
      return;
    default:
      ADD_FAILURE() << "SquaredDifference test does not carry dtype " << static_cast<int>(dtype) << ".";
      return;
  }
}

float LoadValue(const lite::Tensor *tensor, int index, TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat32:
      return reinterpret_cast<const float *>(tensor->data())[index];
    case kNumberTypeInt32:
      return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
    case kNumberTypeInt16:
      return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    case kNumberTypeComplex64:
      return reinterpret_cast<const float *>(tensor->data())[index * kComplexComponents];
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
    default:
      ADD_FAILURE() << "SquaredDifference test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}

// The offset of output element `flat` in an input of `in_shape`: a unit extent reads the same input value on
// every output position it broadcasts over.
size_t BroadcastOffset(int flat, const std::vector<int> &out_shape, const std::vector<int> &in_shape) {
  if (in_shape.size() > out_shape.size()) {
    ADD_FAILURE() << "SquaredDifference test: an input rank " << in_shape.size() << " exceeds the output rank "
                  << out_shape.size() << ".";
    return 0;
  }
  std::vector<int> coord(out_shape.size());
  int remainder = flat;
  for (int d = static_cast<int>(out_shape.size()) - 1; d >= 0; --d) {
    coord[static_cast<size_t>(d)] = remainder % out_shape[static_cast<size_t>(d)];
    remainder /= out_shape[static_cast<size_t>(d)];
  }
  const size_t lead = out_shape.size() - in_shape.size();
  size_t offset = 0;
  for (size_t d = 0; d < in_shape.size(); ++d) {
    // A unit extent of the input reads the same value on every output position it broadcasts over.
    const int component = (in_shape[d] == kUnitExtent) ? 0 : coord[lead + d];
    offset = offset * static_cast<size_t>(in_shape[d]) + static_cast<size_t>(component);
  }
  return offset;
}

size_t ShapeElements(const std::vector<int> &shape) {
  size_t count = 1;
  for (int dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  return count;
}

std::vector<float> Reference(const std::vector<float> &a, const std::vector<int> &shape_a, const std::vector<float> &b,
                             const std::vector<int> &shape_b, const std::vector<int> &out_shape) {
  std::vector<float> result(ShapeElements(out_shape));
  for (size_t flat = 0; flat < result.size(); ++flat) {
    const float diff = a[BroadcastOffset(static_cast<int>(flat), out_shape, shape_a)] -
                       b[BroadcastOffset(static_cast<int>(flat), out_shape, shape_b)];
    result[flat] = diff * diff;
  }
  return result;
}
}  // namespace

class TestDSP_SquaredDifference : public DSPCommonTest {
 public:
  // One pass over the real types: the output is the squared difference of the broadcast inputs.
  void RunCase(TypeId dtype, const std::vector<int> &shape0, const std::vector<int> &shape1,
               const std::vector<int> &out_shape, float tolerance, bool dynamic_first = false) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SquaredDifference;

    auto *input0 = new lite::Tensor(dtype, shape0, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
    auto *input1 = new lite::Tensor(dtype, shape1, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
    std::vector<float> a(static_cast<size_t>(input0->ElementsNum()));
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = InputValue(static_cast<int>(i));
      StoreValue(input0, static_cast<int>(i), dtype, a[i], 0.0f);
    }
    std::vector<float> b(static_cast<size_t>(input1->ElementsNum()));
    for (size_t i = 0; i < b.size(); ++i) {
      b[i] = InputValue(static_cast<int>(i) + kOtherShift);
      StoreValue(input1, static_cast<int>(i), dtype, b[i], 0.0f);
    }
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    if (dynamic_first) {
      auto dynamic_shape = out_shape;
      dynamic_shape[0] = kDynamicDim;
      output->set_shape(dynamic_shape);
    }
    std::vector<lite::Tensor *> inputs = {input0, input1};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SquaredDifference};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    if (dynamic_first) {
      // The creator skipped CheckSpecs while the output held -1 and an unsettled shape leaves Prepare nothing
      // to decide; Run has to settle the shapes again once they arrive.
      output->set_shape(out_shape);
    }
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto expected = Reference(a, shape0, b, shape1, out_shape);
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_LE(std::fabs(LoadValue(output, static_cast<int>(i), dtype) - expected[i]), tolerance)
        << "squared_difference differs at element " << i;
    }

    delete kernel;
    delete ctx;
    delete input0;
    delete input1;
    delete output;
    UninitDSPRuntime();
  }

  // Complex inputs keep the complex width: (dr + di i)^2 = (dr^2 - di^2) + 2 dr di i.
  void RunComplexCase(const std::vector<int> &shape0, const std::vector<int> &shape1,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SquaredDifference;

    auto *input0 = new lite::Tensor(kNumberTypeComplex64, shape0, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
    auto *input1 = new lite::Tensor(kNumberTypeComplex64, shape1, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
    std::vector<float> real0(static_cast<size_t>(input0->ElementsNum()));
    std::vector<float> imag0(static_cast<size_t>(input0->ElementsNum()));
    auto *data0 = reinterpret_cast<float *>(input0->MutableData());
    for (size_t i = 0; i < real0.size(); ++i) {
      real0[i] = InputValue(static_cast<int>(i));
      imag0[i] = ImagValue(static_cast<int>(i));
      data0[i * kComplexComponents] = real0[i];
      data0[i * kComplexComponents + kImagOffset] = imag0[i];
    }
    std::vector<float> real1(static_cast<size_t>(input1->ElementsNum()));
    std::vector<float> imag1(static_cast<size_t>(input1->ElementsNum()));
    auto *data1 = reinterpret_cast<float *>(input1->MutableData());
    for (size_t i = 0; i < real1.size(); ++i) {
      real1[i] = InputValue(static_cast<int>(i) + kOtherShift);
      imag1[i] = ImagValue(static_cast<int>(i) + kOtherShift);
      data1[i * kComplexComponents] = real1[i];
      data1[i * kComplexComponents + kImagOffset] = imag1[i];
    }
    auto *output = new lite::Tensor(kNumberTypeComplex64, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input0, input1};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeComplex64, NHWC,
                             schema::PrimitiveType_SquaredDifference};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *out_data = reinterpret_cast<const float *>(output->data());
    for (size_t flat = 0; flat < ShapeElements(out_shape); ++flat) {
      const size_t i0 = BroadcastOffset(static_cast<int>(flat), out_shape, shape0);
      const size_t i1 = BroadcastOffset(static_cast<int>(flat), out_shape, shape1);
      const float diff_real = real0[i0] - real1[i1];
      const float diff_imag = imag0[i0] - imag1[i1];
      ASSERT_LE(std::fabs(out_data[flat * kComplexComponents] - (diff_real * diff_real - diff_imag * diff_imag)),
                kComplexErrBound)
        << "squared_difference real part differs at element " << flat;
      ASSERT_LE(std::fabs(out_data[flat * kComplexComponents + kImagOffset] - 2.0f * diff_real * diff_imag),
                kComplexErrBound)
        << "squared_difference imaginary part differs at element " << flat;
    }

    delete kernel;
    delete ctx;
    delete input0;
    delete input1;
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the shapes and the widths are settled in CheckSpecs.
  void ExpectRejected(const std::vector<int> &shape0, const std::vector<int> &shape1, const std::vector<int> &out_shape,
                      TypeId input1_dtype = kNumberTypeFloat32, TypeId out_dtype = kNumberTypeFloat32) {
    InitDSPRuntime();
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SquaredDifference;

    auto *input0 = new lite::Tensor(kNumberTypeFloat32, shape0, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
    auto *input1 = new lite::Tensor(input1_dtype, shape1, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
    auto *output = new lite::Tensor(out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input0, input1};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                             schema::PrimitiveType_SquaredDifference};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input0;
    delete input1;
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SquaredDifference, Fp32) {
  RunCase(kNumberTypeFloat32, {kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, kFp32ErrBound);
}
TEST_F(TestDSP_SquaredDifference, Fp16) {
  RunCase(kNumberTypeFloat16, {kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, kFp16ErrBound);
}
TEST_F(TestDSP_SquaredDifference, Int16) {
  RunCase(kNumberTypeInt16, {kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, 0.0f);
}
TEST_F(TestDSP_SquaredDifference, Int32) {
  RunCase(kNumberTypeInt32, {kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, 0.0f);
}
TEST_F(TestDSP_SquaredDifference, Complex64) {
  RunComplexCase({kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols});
}
// A second input of the same shape reads every position one-to-one.
TEST_F(TestDSP_SquaredDifference, SameShape) {
  RunCase(kNumberTypeFloat32, {kRows, kCols}, {kRows, kCols}, {kRows, kCols}, kFp32ErrBound);
}
// A one-dimensional operand broadcasts along the leading axis.
TEST_F(TestDSP_SquaredDifference, VectorBroadcast) {
  RunCase(kNumberTypeFloat32, {kRows, kCols}, {kCols}, {kRows, kCols}, kFp32ErrBound);
}
// The creator skips CheckSpecs while the output shape still carries -1; Prepare waits for the settled shape
// and Run re-checks it before the launch.
TEST_F(TestDSP_SquaredDifference, DynamicShapeSettlesBeforeRun) {
  RunCase(kNumberTypeFloat32, {kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, kFp32ErrBound, true);
}
// A resize stops once the output shape is inferred; a widened input is only caught by Run's own check.
TEST_F(TestDSP_SquaredDifference, ResizeChangesAnInputShape) {
  InitDSPRuntime();
  auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  ASSERT_NE(param, nullptr);
  (void)memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_SquaredDifference;

  auto *input0 = new lite::Tensor(kNumberTypeFloat32, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
  auto *input1 = new lite::Tensor(kNumberTypeFloat32, {kBroadcastRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
  auto *output = new lite::Tensor(kNumberTypeFloat32, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
  std::vector<lite::Tensor *> inputs = {input0, input1};
  std::vector<lite::Tensor *> outputs = {output};

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                           schema::PrimitiveType_SquaredDifference};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, param, ctx, key);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
  ASSERT_EQ(kernel->Run(), lite::RET_OK);

  input1->set_shape({kBroadcastRows, kCols + 1});
  ASSERT_EQ(kernel->ReSize(), lite::RET_OK);
  ASSERT_EQ(kernel->Run(), lite::RET_ERROR);

  delete kernel;
  delete ctx;
  delete input0;
  delete input1;
  delete output;
  UninitDSPRuntime();
}
// Extents that differ and are not one cannot broadcast.
TEST_F(TestDSP_SquaredDifference, BroadcastMismatchIsRejected) {
  ExpectRejected({kRows, kCols}, {kBroadcastRows, kCols - 1}, {kRows, kCols});
}
// The output has to be the broadcast shape.
TEST_F(TestDSP_SquaredDifference, OutputShapeIsRejected) {
  ExpectRejected({kRows, kCols}, {kBroadcastRows, kCols}, {kCols, kRows});
}
// Both inputs carry the same width.
TEST_F(TestDSP_SquaredDifference, InputDtypeIsRejected) {
  ExpectRejected({kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, kNumberTypeFloat16);
}
// The output carries the input width.
TEST_F(TestDSP_SquaredDifference, OutputDtypeIsRejected) {
  ExpectRejected({kRows, kCols}, {kBroadcastRows, kCols}, {kRows, kCols}, kNumberTypeFloat32, kNumberTypeFloat16);
}
// The device parameter block reads at most eight axes.
TEST_F(TestDSP_SquaredDifference, RankBeyondDeviceLimitIsRejected) {
  const std::vector<int> deep(static_cast<size_t>(kTooDeepRank), kUnitExtent);
  ExpectRejected(deep, deep, deep);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
