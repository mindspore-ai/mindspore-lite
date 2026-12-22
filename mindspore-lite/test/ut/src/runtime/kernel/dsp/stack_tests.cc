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
#include "nnacl_c/stack_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kRows = 2;
constexpr int kCols = 3;
constexpr int kInputRank = 2;
constexpr int kInputCount = 3;
constexpr int kPairInputCount = 2;
constexpr int kElementCount = kRows * kCols;
constexpr int kValueStride = 10;
constexpr int kAxisFirst = 0;
constexpr int kAxisMiddle = 1;
constexpr int kAxisLast = 2;
constexpr int kNegativeAxis = -1;
constexpr int kInvalidAxis = 3;
constexpr int kDynamicDim = -1;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;
constexpr float kComplexErrBound = 1e-5f;

// Every input carries distinct values, so a wrong join order cannot pass.
float ValueOf(int input, int element) { return static_cast<float>(input * kValueStride + element); }
float ImagOf(int input, int element) { return 0.5f * ValueOf(input, element); }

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
      ADD_FAILURE() << "Stack test does not carry dtype " << static_cast<int>(dtype) << ".";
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
      ADD_FAILURE() << "Stack test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}

float LoadImag(const lite::Tensor *tensor, int index) {
  return reinterpret_cast<const float *>(tensor->data())[index * kComplexComponents + kImagOffset];
}
}  // namespace

class TestDSP_Stack : public DSPCommonTest {
 public:
  // One pass: the new axis holds the inputs in join order and every other axis keeps the input shape.
  void RunCase(TypeId dtype, int axis, const std::vector<int> &out_shape, float tolerance) {
    InitDSPRuntime();
    auto *param = static_cast<StackParameter *>(malloc(sizeof(StackParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(StackParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Stack;
    param->axis_ = axis;

    std::vector<lite::Tensor *> inputs;
    std::vector<std::vector<float>> real(static_cast<size_t>(kInputCount));
    std::vector<std::vector<float>> imag(static_cast<size_t>(kInputCount));
    for (int t = 0; t < kInputCount; ++t) {
      auto *input = new lite::Tensor(dtype, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
      real[static_cast<size_t>(t)].resize(kElementCount);
      imag[static_cast<size_t>(t)].resize(kElementCount);
      for (int j = 0; j < kElementCount; ++j) {
        real[static_cast<size_t>(t)][static_cast<size_t>(j)] = ValueOf(t, j);
        imag[static_cast<size_t>(t)][static_cast<size_t>(j)] = ImagOf(t, j);
        StoreValue(input, j, dtype, real[static_cast<size_t>(t)][static_cast<size_t>(j)],
                   imag[static_cast<size_t>(t)][static_cast<size_t>(j)]);
      }
      inputs.push_back(input);
    }
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Stack};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const int normalized = (axis < 0) ? axis + kInputRank + 1 : axis;
    const int in_shape[kInputRank] = {kRows, kCols};
    int inner = 1;
    for (int d = normalized; d < kInputRank; ++d) {
      inner *= in_shape[d];
    }
    for (int t = 0; t < kInputCount; ++t) {
      for (int j = 0; j < kElementCount; ++j) {
        const int out_index = ((j / inner) * kInputCount + t) * inner + (j % inner);
        const float got = LoadValue(output, out_index, dtype);
        ASSERT_LE(std::fabs(got - real[static_cast<size_t>(t)][static_cast<size_t>(j)]), tolerance)
          << "stack differs at input " << t << " element " << j;
        if (dtype == kNumberTypeComplex64) {
          ASSERT_LE(std::fabs(LoadImag(output, out_index) - imag[static_cast<size_t>(t)][static_cast<size_t>(j)]),
                    tolerance)
            << "stack imaginary part differs at input " << t << " element " << j;
        }
      }
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the shapes, widths and the join axis are settled in CheckSpecs.
  void ExpectRejected(const std::vector<std::vector<int>> &shapes, int axis, const std::vector<int> &out_shape,
                      TypeId other_dtype = kNumberTypeFloat32) {
    InitDSPRuntime();
    auto *param = static_cast<StackParameter *>(malloc(sizeof(StackParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(StackParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Stack;
    param->axis_ = axis;

    std::vector<lite::Tensor *> inputs;
    for (size_t i = 0; i < shapes.size(); ++i) {
      const TypeId dtype = (i == 0) ? kNumberTypeFloat32 : other_dtype;
      auto *input = new lite::Tensor(dtype, shapes[i], NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
      inputs.push_back(input);
    }
    auto *output = new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Stack};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // A rank-zero input names no axis: once the output shape settles, Prepare has to refuse it rather than
  // leave the error to Run.
  void ExpectScalarShapeRejectedAtPrepare() {
    InitDSPRuntime();
    auto *param = static_cast<StackParameter *>(malloc(sizeof(StackParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(StackParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Stack;
    param->axis_ = kAxisFirst;

    std::vector<lite::Tensor *> inputs;
    for (int t = 0; t < kInputCount; ++t) {
      auto *input = new lite::Tensor(kNumberTypeFloat32, {}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
      inputs.push_back(input);
    }
    auto *output = new lite::Tensor(kNumberTypeFloat32, {kInputCount}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    output->set_shape({kDynamicDim});  // The creator skips CheckSpecs while the output still holds -1.
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Stack};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    output->set_shape({kInputCount});
    EXPECT_EQ(kernel->Prepare(), lite::RET_ERROR);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Stack, Fp32) { RunCase(kNumberTypeFloat32, kAxisFirst, {kInputCount, kRows, kCols}, kFp32ErrBound); }
TEST_F(TestDSP_Stack, Fp16) { RunCase(kNumberTypeFloat16, kAxisFirst, {kInputCount, kRows, kCols}, kFp16ErrBound); }
TEST_F(TestDSP_Stack, Int16) { RunCase(kNumberTypeInt16, kAxisFirst, {kInputCount, kRows, kCols}, 0.0f); }
TEST_F(TestDSP_Stack, Int32) { RunCase(kNumberTypeInt32, kAxisFirst, {kInputCount, kRows, kCols}, 0.0f); }
TEST_F(TestDSP_Stack, Complex64) {
  RunCase(kNumberTypeComplex64, kAxisFirst, {kInputCount, kRows, kCols}, kComplexErrBound);
}
// The new axis can sit between the input axes.
TEST_F(TestDSP_Stack, AxisMiddle) {
  RunCase(kNumberTypeFloat32, kAxisMiddle, {kRows, kInputCount, kCols}, kFp32ErrBound);
}
// The new axis can sit after the input axes.
TEST_F(TestDSP_Stack, AxisLast) { RunCase(kNumberTypeFloat32, kAxisLast, {kRows, kCols, kInputCount}, kFp32ErrBound); }
// A negative axis counts from the tail of the output shape.
TEST_F(TestDSP_Stack, NegativeAxis) {
  RunCase(kNumberTypeFloat32, kNegativeAxis, {kRows, kCols, kInputCount}, kFp32ErrBound);
}
// Inputs have to share one shape.
TEST_F(TestDSP_Stack, InputShapesDifferIsRejected) {
  ExpectRejected({{kRows, kCols}, {kRows, kCols + 1}}, kAxisFirst, {kPairInputCount, kRows, kCols});
}
// Inputs have to share one width.
TEST_F(TestDSP_Stack, InputDtypeIsRejected) {
  ExpectRejected({{kRows, kCols}, {kRows, kCols}}, kAxisFirst, {kPairInputCount, kRows, kCols}, kNumberTypeFloat16);
}
// The apply axis has to name a slot of the output shape.
TEST_F(TestDSP_Stack, AxisIsRejected) {
  ExpectRejected({{kRows, kCols}, {kRows, kCols}}, kInvalidAxis, {kPairInputCount, kRows, kCols});
}
// The output is the input shape with one more axis.
TEST_F(TestDSP_Stack, OutputShapeIsRejected) {
  ExpectRejected({{kRows, kCols}, {kRows, kCols}}, kAxisFirst, {kRows, kCols});
}
// A rank-zero input is refused as soon as the shapes settle, not left to Run.
TEST_F(TestDSP_Stack, ScalarInputIsRejectedAtPrepare) { ExpectScalarShapeRejectedAtPrepare(); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
