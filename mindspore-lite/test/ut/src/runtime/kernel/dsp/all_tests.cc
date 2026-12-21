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
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kRows = 2;
constexpr int kCols = 3;
constexpr int kUnitExtent = 1;
constexpr int kDynamicDim = -1;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
constexpr int kInputCountRejected = 2;
constexpr int kOutputCountRejected = 2;
constexpr int kScaleOffset = 1;

TypeId ExpectedOutType(TypeId in_dtype) {
  if (in_dtype == kNumberTypeComplex64) {
    return kNumberTypeFloat32;
  }
  return in_dtype;
}

void FillComplexInput(lite::Tensor *input, bool has_zero) {
  const size_t count = static_cast<size_t>(input->ElementsNum());
  auto *data = reinterpret_cast<float *>(input->MutableData());
  for (size_t i = 0; i < count; ++i) {
    const bool zero = has_zero && (i == 0);
    const float value = zero ? 0.0f : static_cast<float>(i + kScaleOffset);
    data[i * kComplexComponents] = value;
    data[i * kComplexComponents + kImagOffset] = value;
  }
}

void FillFloatInput(lite::Tensor *input, bool has_zero) {
  const size_t count = static_cast<size_t>(input->ElementsNum());
  if (input->data_type() == kNumberTypeFloat16) {
    auto *data = reinterpret_cast<uint16_t *>(input->MutableData());
    for (size_t i = 0; i < count; ++i) {
      const bool zero = has_zero && (i == 0);
      data[i] = Fp32ToFp16(zero ? 0.0f : static_cast<float>(i + kScaleOffset));
    }
    return;
  }
  auto *data = reinterpret_cast<float *>(input->MutableData());
  for (size_t i = 0; i < count; ++i) {
    const bool zero = has_zero && (i == 0);
    data[i] = zero ? 0.0f : static_cast<float>(i + kScaleOffset);
  }
}

template <typename T>
void FillIntegerInput(lite::Tensor *input, bool has_zero) {
  const size_t count = static_cast<size_t>(input->ElementsNum());
  auto *data = reinterpret_cast<T *>(input->MutableData());
  for (size_t i = 0; i < count; ++i) {
    const bool zero = has_zero && (i == 0);
    data[i] = zero ? static_cast<T>(0) : static_cast<T>(i + kScaleOffset);
  }
}

void FillInput(lite::Tensor *input, bool has_zero) {
  switch (input->data_type()) {
    case kNumberTypeComplex64:
      FillComplexInput(input, has_zero);
      return;
    case kNumberTypeFloat16:
    case kNumberTypeFloat32:
      FillFloatInput(input, has_zero);
      return;
    case kNumberTypeInt16:
      FillIntegerInput<int16_t>(input, has_zero);
      return;
    case kNumberTypeInt32:
      FillIntegerInput<int32_t>(input, has_zero);
      return;
    default:
      ADD_FAILURE() << "All test does not know input dtype " << static_cast<int>(input->data_type()) << ".";
      return;
  }
}

bool ResultIsOne(const lite::Tensor *output) {
  const void *data = output->data();
  switch (output->data_type()) {
    case kNumberTypeFloat32:
      return reinterpret_cast<const float *>(data)[0] == 1.0f;
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[0]) == 1.0f;
    case kNumberTypeInt16:
      return reinterpret_cast<const int16_t *>(data)[0] == 1;
    case kNumberTypeInt32:
      return reinterpret_cast<const int32_t *>(data)[0] == 1;
    default:
      ADD_FAILURE() << "All test does not know output dtype " << static_cast<int>(output->data_type()) << ".";
      return false;
  }
}
}  // namespace

class TestDSP_All : public DSPCommonTest {
 public:
  lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    return tensor;
  }

  OpParameter *CreateParam() {
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    if (param == nullptr) {
      return nullptr;
    }
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_All;
    param->thread_num_ = 1;
    return param;
  }

  void RunCase(TypeId in_dtype, const std::vector<int> &in_shape, const std::vector<int> &out_shape, bool has_zero,
               bool dynamic_first = false) {
    InitDSPRuntime();
    auto *input = MakeTensor(in_dtype, in_shape);
    auto *output = MakeTensor(ExpectedOutType(in_dtype), out_shape);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    FillInput(input, has_zero);
    if (dynamic_first) {
      output->set_shape({kDynamicDim});
    }
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_All};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    if (dynamic_first) {
      output->set_shape(out_shape);
    }
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(ResultIsOne(output), !has_zero);

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  void ExpectRejected(TypeId in_dtype, TypeId out_dtype, const std::vector<int> &out_shape, int input_count = 1,
                      int output_count = 1) {
    InitDSPRuntime();
    auto *input = MakeTensor(in_dtype, {kRows, kCols});
    auto *output = MakeTensor(out_dtype, out_shape);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    std::vector<lite::Tensor *> inputs(input_count, input);
    std::vector<lite::Tensor *> outputs(output_count, output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_All};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_All, All_Fp32) { RunCase(kNumberTypeFloat32, {kRows, kCols}, {}, false); }
TEST_F(TestDSP_All, All_Fp32Zero) { RunCase(kNumberTypeFloat32, {kRows, kCols}, {}, true); }
TEST_F(TestDSP_All, All_Fp32KeepDims) { RunCase(kNumberTypeFloat32, {kRows, kCols}, {kUnitExtent, kUnitExtent}, true); }
TEST_F(TestDSP_All, All_Fp16) { RunCase(kNumberTypeFloat16, {kRows, kCols}, {}, false); }
TEST_F(TestDSP_All, All_Int16) { RunCase(kNumberTypeInt16, {kRows, kCols}, {}, true); }
TEST_F(TestDSP_All, All_Int32) { RunCase(kNumberTypeInt32, {kRows, kCols}, {kUnitExtent, kUnitExtent}, false); }
TEST_F(TestDSP_All, All_Complex64) { RunCase(kNumberTypeComplex64, {kRows, kCols}, {}, true); }
// The creator skips CheckSpecs while the output shape still carries -1; Prepare waits for the settled shape
// and Run re-checks it before the launch.
TEST_F(TestDSP_All, DynamicShapeSettlesBeforeRun) { RunCase(kNumberTypeFloat32, {kRows, kCols}, {}, true, true); }
// A reduced value keeps the input rank with unit extents, or collapses to a scalar.
TEST_F(TestDSP_All, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kUnitExtent, kUnitExtent, kUnitExtent});
}
// Non-complex inputs keep their width; complex inputs write the float width.
TEST_F(TestDSP_All, OutputDtypeIsRejected) { ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, {}); }
TEST_F(TestDSP_All, ComplexOutputDtypeIsRejected) { ExpectRejected(kNumberTypeComplex64, kNumberTypeComplex64, {}); }
TEST_F(TestDSP_All, InputCountIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {}, kInputCountRejected, 1);
}
TEST_F(TestDSP_All, OutputCountIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {}, 1, kOutputCountRejected);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
