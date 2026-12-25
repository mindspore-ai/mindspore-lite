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
#include "nnacl_c/split_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kDim0 = 2;
constexpr int kDim1 = 4;
constexpr int kDim2 = 3;
constexpr int kAxis = 1;
constexpr int kHalf = kDim1 / 2;
constexpr int kNumSplits = 2;
constexpr int kUnequalDim = 5;
constexpr int kUnequalSmall = 2;
constexpr int kUnequalLarge = 3;
constexpr int kNegativeAxis = -1;
constexpr int kTailSmall = 1;
constexpr int kTailLarge = kDim2 - kTailSmall;
constexpr int kShortSlice = 1;
constexpr int kOffByOne = 1;
constexpr int kInvalidAxis = 3;
constexpr int kDynamicDim = -1;
constexpr int kInputValueModulus = 23;
constexpr int kInputValueCenter = 11;
constexpr int kImagShift = 7;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;

// Integer values are carried by every dtype in the FT04 list without rounding.
float InputValue(int index) { return static_cast<float>((index % kInputValueModulus) - kInputValueCenter); }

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
      ADD_FAILURE() << "Split test does not carry dtype " << static_cast<int>(dtype) << ".";
      return;
  }
}

float LoadReal(const lite::Tensor *tensor, int index, TypeId dtype) {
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
      ADD_FAILURE() << "Split test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}

float LoadImag(const lite::Tensor *tensor, int index) {
  return reinterpret_cast<const float *>(tensor->data())[index * kComplexComponents + kImagOffset];
}

int ShapeProduct(const std::vector<int> &shape, size_t begin, size_t end) {
  int product = 1;
  for (size_t i = begin; i < end; ++i) {
    product *= shape[i];
  }
  return product;
}

// The reference the device implements: output o holds the contiguous slices of the input along the axis.
std::vector<std::vector<float>> ReferenceSplit(const std::vector<float> &input, const std::vector<int> &in_shape,
                                               int axis, const std::vector<std::vector<int>> &out_shapes) {
  if (axis < 0) {
    axis += static_cast<int>(in_shape.size());
  }
  const int outer = ShapeProduct(in_shape, 0, static_cast<size_t>(axis));
  const int inner = ShapeProduct(in_shape, static_cast<size_t>(axis) + 1, in_shape.size());
  const int axis_extent = in_shape[static_cast<size_t>(axis)];
  std::vector<std::vector<float>> outputs;
  int offset = 0;
  for (const auto &out_shape : out_shapes) {
    const int size = out_shape[static_cast<size_t>(axis)];
    std::vector<float> output(static_cast<size_t>(outer) * size * inner);
    for (int o = 0; o < outer; ++o) {
      const int in_base = (o * axis_extent + offset) * inner;
      const int out_base = o * size * inner;
      for (int j = 0; j < size * inner; ++j) {
        output[static_cast<size_t>(out_base + j)] = input[static_cast<size_t>(in_base + j)];
      }
    }
    outputs.push_back(output);
    offset += size;
  }
  return outputs;
}
}  // namespace

class TestDSP_Split : public DSPCommonTest {
 public:
  // One pass: the outputs hold the slices of the input along the axis.
  void RunCase(TypeId dtype, const std::vector<int> &in_shape, int axis,
               const std::vector<std::vector<int>> &out_shapes, float tolerance, bool with_sizes_operand = false,
               bool dynamic_first = false) {
    InitDSPRuntime();
    auto *param = static_cast<SplitParameter *>(malloc(sizeof(SplitParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SplitParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Split;
    param->num_split_ = static_cast<int>(out_shapes.size());
    param->split_dim_ = axis;
    const int axis_index = (axis < 0) ? axis + static_cast<int>(in_shape.size()) : axis;

    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    const int in_count = static_cast<int>(input->ElementsNum());
    std::vector<float> real(static_cast<size_t>(in_count));
    std::vector<float> imag(static_cast<size_t>(in_count));
    for (int i = 0; i < in_count; ++i) {
      real[static_cast<size_t>(i)] = InputValue(i);
      imag[static_cast<size_t>(i)] = InputValue(i + kImagShift);
      StoreValue(input, i, dtype, real[static_cast<size_t>(i)], imag[static_cast<size_t>(i)]);
    }
    std::vector<lite::Tensor *> inputs = {input};

    if (with_sizes_operand) {
      auto *sizes =
        new lite::Tensor(kNumberTypeInt32, {static_cast<int>(out_shapes.size())}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, sizes->MallocData(allocator_));
      for (size_t i = 0; i < out_shapes.size(); ++i) {
        reinterpret_cast<int32_t *>(sizes->MutableData())[i] = out_shapes[i][static_cast<size_t>(axis_index)];
      }
      inputs.push_back(sizes);
    }

    std::vector<lite::Tensor *> outputs;
    for (const auto &shape : out_shapes) {
      auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
      outputs.push_back(output);
    }
    if (dynamic_first) {
      auto dynamic_shape = out_shapes[0];
      dynamic_shape[static_cast<size_t>(axis_index)] = kDynamicDim;
      outputs[0]->set_shape(dynamic_shape);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Split};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    if (dynamic_first) {
      // The creator skipped CheckSpecs while the first output held -1 and an unsettled shape leaves Prepare
      // nothing to settle; Run has to resolve the shapes once they arrive.
      for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i]->set_shape(out_shapes[i]);
      }
    }
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto expected_real = ReferenceSplit(real, in_shape, axis, out_shapes);
    const auto expected_imag = ReferenceSplit(imag, in_shape, axis, out_shapes);
    for (size_t o = 0; o < outputs.size(); ++o) {
      const int count = static_cast<int>(outputs[o]->ElementsNum());
      for (int i = 0; i < count; ++i) {
        const float got_real = LoadReal(outputs[o], i, dtype);
        ASSERT_LE(std::fabs(got_real - expected_real[o][static_cast<size_t>(i)]), tolerance)
          << "split differs at output " << o << " element " << i;
        if (dtype == kNumberTypeComplex64) {
          ASSERT_LE(std::fabs(LoadImag(outputs[o], i) - expected_imag[o][static_cast<size_t>(i)]), tolerance)
            << "split imaginary part differs at output " << o << " element " << i;
        }
      }
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *output : outputs) {
      delete output;
    }
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the shapes and the split count are settled in CheckSpecs.
  void ExpectRejected(int num_split, int axis, const std::vector<std::vector<int>> &out_shapes, TypeId out_dtype) {
    InitDSPRuntime();
    auto *param = static_cast<SplitParameter *>(malloc(sizeof(SplitParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SplitParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Split;
    param->num_split_ = num_split;
    param->split_dim_ = axis;

    auto *input = new lite::Tensor(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    std::vector<lite::Tensor *> outputs;
    for (const auto &shape : out_shapes) {
      auto *output = new lite::Tensor(out_dtype, shape, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
      outputs.push_back(output);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Split};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    for (auto *output : outputs) {
      delete output;
    }
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the split sizes operand has to carry int32 values.
  void ExpectSizesOperandRejected(TypeId sizes_dtype) {
    InitDSPRuntime();
    auto *param = static_cast<SplitParameter *>(malloc(sizeof(SplitParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SplitParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Split;
    param->num_split_ = kNumSplits;
    param->split_dim_ = kAxis;

    auto *input = new lite::Tensor(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *sizes = new lite::Tensor(sizes_dtype, {kNumSplits}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, sizes->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input, sizes};
    std::vector<lite::Tensor *> outputs;
    for (int i = 0; i < kNumSplits; ++i) {
      auto *output = new lite::Tensor(kNumberTypeFloat32, {kDim0, kHalf, kDim2}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
      outputs.push_back(output);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Split};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete sizes;
    for (auto *output : outputs) {
      delete output;
    }
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Split, Fp32) {
  RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}},
          kFp32ErrBound);
}
TEST_F(TestDSP_Split, Fp16) {
  RunCase(kNumberTypeFloat16, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}},
          kFp16ErrBound);
}
TEST_F(TestDSP_Split, Int16) {
  RunCase(kNumberTypeInt16, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}}, 0.0f);
}
TEST_F(TestDSP_Split, Int32) {
  RunCase(kNumberTypeInt32, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}}, 0.0f);
}
TEST_F(TestDSP_Split, Complex64) {
  RunCase(kNumberTypeComplex64, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}},
          kFp32ErrBound);
}
// Unequal slices: the extents come from the outputs, not from an even division.
TEST_F(TestDSP_Split, UnequalSlices) {
  RunCase(kNumberTypeFloat32, {kDim0, kUnequalDim, kDim2}, kAxis,
          {{kDim0, kUnequalSmall, kDim2}, {kDim0, kUnequalLarge, kDim2}}, kFp32ErrBound);
}
// A negative axis counts from the tail of the input shape.
TEST_F(TestDSP_Split, NegativeAxis) {
  RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, kNegativeAxis,
          {{kDim0, kDim1, kTailSmall}, {kDim0, kDim1, kTailLarge}}, kFp32ErrBound);
}
// A graph may carry the split sizes as a second int32 input instead of the attribute.
TEST_F(TestDSP_Split, SplitSizesOperand) {
  RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}},
          kFp32ErrBound, true);
}
// The creator skips CheckSpecs while an output shape still carries -1; Prepare waits for the settled shapes
// and Run re-resolves them before the launch.
TEST_F(TestDSP_Split, DynamicShapeSettlesBeforeRun) {
  RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}},
          kFp32ErrBound, false, true);
}
// The output count has to be the split count the parameter carries.
TEST_F(TestDSP_Split, OutputCountIsRejected) {
  ExpectRejected(kNumSplits - 1, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}}, kNumberTypeFloat32);
}
// The axis has to name one of the input axes.
TEST_F(TestDSP_Split, AxisIsRejected) {
  ExpectRejected(kNumSplits, kInvalidAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}}, kNumberTypeFloat32);
}
// The slices have to cover the axis exactly; a shorter sum leaves input values unnamed.
TEST_F(TestDSP_Split, SliceSumIsRejected) {
  ExpectRejected(kNumSplits, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kShortSlice, kDim2}}, kNumberTypeFloat32);
}
// The outputs keep every axis the split does not cut.
TEST_F(TestDSP_Split, OutputShapeIsRejected) {
  ExpectRejected(kNumSplits, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2 + kOffByOne}}, kNumberTypeFloat32);
}
// Every output carries the input width.
TEST_F(TestDSP_Split, OutputDtypeIsRejected) {
  ExpectRejected(kNumSplits, kAxis, {{kDim0, kHalf, kDim2}, {kDim0, kHalf, kDim2}}, kNumberTypeFloat16);
}
// The split sizes operand has to carry int32 values.
TEST_F(TestDSP_Split, SplitSizesDtypeIsRejected) { ExpectSizesOperandRejected(kNumberTypeInt16); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
