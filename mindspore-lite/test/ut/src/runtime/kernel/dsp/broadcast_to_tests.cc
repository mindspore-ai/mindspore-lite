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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/broadcast_to_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
// The armc case walks a row vector into a square matrix and a 1x1x8 tensor into a 2x3x8 one, so those
// shapes are repeated here: every output element then has exactly one source element, and a stride
// computed wrong reads a different one.
constexpr int kSingletonDim = 1;
constexpr int kRowLen = 16;
constexpr int kCubeBatch = 2;
constexpr int kCubeHeight = 3;
constexpr int kCubeDepth = 8;
constexpr int kUnsupportedRank = 9;
constexpr int kValueModulus = 64;
constexpr int kValueMiddle = 32;
// Half a unit per block of kValueModulus elements, still exact in fp16.
constexpr double kFractionStep = 0.5;
// A complex element is a real part and an imaginary part, and the imaginary part is the second one.
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
// A singleton inside the shape rather than in front of it: the dimensions on either side of it keep their
// own strides, which is the case a stride accumulated from the inside out gets wrong.
constexpr int kFourRows = 4;
constexpr int kSingleColumn = 1;
constexpr int kEightColumns = 8;
constexpr int kThreeColumns = 3;

OpParameter *MakeBroadcastToParameter() {
  // LiteKernel::~LiteKernel() releases op_parameter_ with free(), so it has to come from malloc.
  auto *param = reinterpret_cast<BroadcastToParameter *>(malloc(sizeof(BroadcastToParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(BroadcastToParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_BroadcastTo);
  return reinterpret_cast<OpParameter *>(param);
}

// The value of element i, distinct for every i a case here reaches.
double ElementValue(int64_t index) {
  const auto whole = static_cast<double>(static_cast<int>(index % kValueModulus) - kValueMiddle);
  return whole + static_cast<double>(index / kValueModulus) * kFractionStep;
}

void WriteElement(void *buffer, size_t index, TypeId dtype, double value) {
  const auto scalar = static_cast<float>(value);
  switch (dtype) {
    case kNumberTypeInt16: {
      auto *data = reinterpret_cast<int16_t *>(buffer);
      data[index] = static_cast<int16_t>(value);
      return;
    }
    case kNumberTypeInt32: {
      auto *data = reinterpret_cast<int32_t *>(buffer);
      data[index] = static_cast<int32_t>(value);
      return;
    }
    case kNumberTypeFloat16: {
      auto *data = reinterpret_cast<uint16_t *>(buffer);
      data[index] = Fp32ToFp16(scalar);
      return;
    }
    case kNumberTypeComplex64: {
      auto *data = reinterpret_cast<float *>(buffer);
      data[index * kComplexComponents] = scalar;
      data[index * kComplexComponents + kImagOffset] = -scalar;
      return;
    }
    default: {
      auto *data = reinterpret_cast<float *>(buffer);
      data[index] = scalar;
      return;
    }
  }
}

lite::Tensor *MakeDataTensor(TypeId dtype, const std::vector<int> &shape, const std::shared_ptr<DSPAllocator> &alloc) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  if (tensor->MallocData(alloc) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    WriteElement(tensor->MutableData(), static_cast<size_t>(i), dtype, ElementValue(i));
  }
  return tensor;
}

// The input element an output index reads. The dimensions line up at their right ends, a singleton of
// the input does not advance, and the strides follow from that. The input stride of a dimension is the
// number of elements the dimensions inside it walk, so it is accumulated from the right and a singleton
// only zeroes its own stride -- letting it into the accumulator would zero every stride outside it.
size_t SourceIndex(size_t out_index, const std::vector<int> &input_shape, const std::vector<int> &output_shape) {
  const auto rank = output_shape.size();
  std::vector<int> extended(rank, kSingletonDim);
  (void)std::copy(input_shape.begin(), input_shape.end(), extended.begin() + (rank - input_shape.size()));
  std::vector<size_t> out_strides(rank, 1);
  std::vector<size_t> in_strides(rank, 0);
  size_t input_stride = 1;
  for (auto i = rank; i > 0; --i) {
    const size_t dim = i - 1;
    if (dim + 1 < rank) {
      out_strides[dim] = out_strides[dim + 1] * static_cast<size_t>(output_shape[dim + 1]);
    }
    in_strides[dim] = extended[dim] == kSingletonDim ? 0 : input_stride;
    input_stride *= static_cast<size_t>(extended[dim]);
  }
  size_t source = 0;
  auto rest = out_index;
  for (size_t i = 0; i < rank; ++i) {
    const auto position = rest / out_strides[i];
    source += position * in_strides[i];
    rest %= out_strides[i];
  }
  return source;
}

void ReferenceOutput(const lite::Tensor *input, lite::Tensor *reference) {
  const auto &input_shape = input->shape();
  const auto &output_shape = reference->shape();
  const auto count = reference->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    const auto source = SourceIndex(static_cast<size_t>(i), input_shape, output_shape);
    WriteElement(reference->MutableData(), static_cast<size_t>(i), reference->data_type(),
                 ElementValue(static_cast<int64_t>(source)));
  }
}

size_t FirstDifferentElement(const lite::Tensor *output, const lite::Tensor *reference) {
  const auto elem_size = lite::DataTypeSize(output->data_type());
  const auto total = static_cast<size_t>(output->ElementsNum()) * elem_size;
  auto *actual = reinterpret_cast<const uint8_t *>(output->data());
  auto *expected = reinterpret_cast<const uint8_t *>(reference->data());
  const auto first_difference = std::mismatch(actual, actual + total, expected);
  return static_cast<size_t>(std::distance(actual, first_difference.first)) / elem_size;
}
}  // namespace

class TestDSP_BroadcastTo : public DSPCommonTest {
 public:
  void RunBroadcastTo(TypeId dtype, const std::vector<int> &input_shape, const std::vector<int> &output_shape) {
    InitDSPRuntime();
    auto *input = MakeDataTensor(dtype, input_shape, allocator_);
    ASSERT_NE(input, nullptr);
    auto *output = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
    std::memset(output->MutableData(), 0, static_cast<size_t>(output->ElementsNum()) * lite::DataTypeSize(dtype));
    auto *reference = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(reference->MallocData(allocator_), lite::RET_OK);
    ReferenceOutput(input, reference);

    auto *param = MakeBroadcastToParameter();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BroadcastTo};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto bad_element = FirstDifferentElement(output, reference);
    ASSERT_EQ(bad_element, static_cast<size_t>(output->ElementsNum())) << "output element " << bad_element;

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    delete reference;
    UninitDSPRuntime();
  }

  // A shape the kernel cannot launch has to be declined, so that the scheduler keeps the tensor on CPU
  // rather than reading data the DSP would have placed elsewhere.
  void ExpectRejected(TypeId dtype, TypeId out_dtype, const std::vector<int> &input_shape,
                      const std::vector<int> &output_shape) {
    InitDSPRuntime();
    auto *input = MakeDataTensor(dtype, input_shape, allocator_);
    ASSERT_NE(input, nullptr);
    auto *output = new lite::Tensor(out_dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
    auto *param = MakeBroadcastToParameter();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BroadcastTo};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_BroadcastTo, BroadcastTo_Fp32) {
  RunBroadcastTo(kNumberTypeFloat32, {kSingletonDim, kRowLen}, {kRowLen, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Fp16) {
  RunBroadcastTo(kNumberTypeFloat16, {kSingletonDim, kRowLen}, {kRowLen, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Int16) {
  RunBroadcastTo(kNumberTypeInt16, {kSingletonDim, kRowLen}, {kRowLen, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Int32) {
  RunBroadcastTo(kNumberTypeInt32, {kSingletonDim, kRowLen}, {kRowLen, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Complex64) {
  RunBroadcastTo(kNumberTypeComplex64, {kSingletonDim, kRowLen}, {kRowLen, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Fp32_ThreeDimensions) {
  RunBroadcastTo(kNumberTypeFloat32, {kSingletonDim, kSingletonDim, kCubeDepth}, {kCubeBatch, kCubeHeight, kCubeDepth});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Fp32_GrownLeadingDim) {
  // Only the leading dimension repeats, which a kernel that lines the shapes up at their left end
  // instead of their right would not get wrong.
  RunBroadcastTo(kNumberTypeFloat32, {kCubeHeight, kRowLen}, {kCubeBatch, kCubeHeight, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Fp32_InnerSingleton) {
  // The repeating dimension sits inside the shape and the dimensions around it keep their own strides,
  // which is the other path the stride arithmetic of a broadcast takes.
  RunBroadcastTo(kNumberTypeFloat32, {kFourRows, kSingleColumn, kEightColumns},
                 {kFourRows, kThreeColumns, kEightColumns});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_Fp32_InnerSingletonTwoDimensions) {
  RunBroadcastTo(kNumberTypeFloat32, {kFourRows, kSingleColumn}, {kFourRows, kEightColumns});
}

TEST_F(TestDSP_BroadcastTo, BroadcastTo_DtypeMismatchIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, {kSingletonDim, kRowLen}, {kRowLen, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_ShorteningRankIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kCubeBatch, kCubeHeight, kRowLen}, {kCubeHeight, kRowLen});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_ForeignDimensionIsRejected) {
  // 8 does not go into 3, so no number of repeats of that row makes up the output.
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kCubeDepth, kCubeDepth}, {kCubeHeight, kCubeHeight});
}
TEST_F(TestDSP_BroadcastTo, BroadcastTo_WideRankIsRejected) {
  auto wide = std::vector<int>(kUnsupportedRank, kSingletonDim);
  auto target = wide;
  target.back() = kRowLen;
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, wide, target);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
