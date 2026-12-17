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
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr size_t kComplexComponents = 2;
constexpr size_t kRealPart = 0;
constexpr size_t kImagPart = 1;
// The operands walk a cycle that never repeats inside the cases below, so a reshape that moved a block instead of
// copying element by element would land a value where another one belongs.
constexpr int kValueCycle = 97;
constexpr int kValueOffset = -48;

bool IsComplex(TypeId t) { return t == kNumberTypeComplex64; }

size_t ElementsOf(const std::vector<int> &shape) {
  size_t n = 1;
  for (int dim : shape) {
    n *= static_cast<size_t>(dim);
  }
  return n;
}

double ValueOf(size_t i) { return static_cast<double>(static_cast<int>(i % kValueCycle) + kValueOffset); }

void Store(void *buf, size_t i, size_t part, TypeId t, double v) {
  const size_t at = IsComplex(t) ? i * kComplexComponents + part : i;
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[at] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
    case kNumberTypeComplex64:
      reinterpret_cast<float *>(buf)[at] = static_cast<float>(v);
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(buf)[at] = static_cast<int16_t>(v);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[at] = static_cast<int32_t>(v);
      break;
    default:
      ADD_FAILURE() << "reshape test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

double Load(const void *buf, size_t i, size_t part, TypeId t) {
  const size_t at = IsComplex(t) ? i * kComplexComponents + part : i;
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[at]));
    case kNumberTypeFloat32:
    case kNumberTypeComplex64:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[at]);
    case kNumberTypeInt16:
      return static_cast<double>(reinterpret_cast<const int16_t *>(buf)[at]);
    case kNumberTypeInt32:
      return static_cast<double>(reinterpret_cast<const int32_t *>(buf)[at]);
    default:
      ADD_FAILURE() << "reshape test: no value was stored for dtype " << static_cast<int>(t) << ".";
      return 0.0;
  }
}
}  // namespace

class TestDSP_Reshape : public DSPCommonTest {
 public:
  // A reshape copies: the output holds the input's elements, in the order they were read.
  void RunReshapeCase(TypeId dtype, const std::vector<int> &in_shape, const std::vector<int> &out_shape,
                      bool with_shape_tensor) {
    InitDSPRuntime();
    const size_t n = ElementsOf(in_shape);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Reshape;

    auto *input = new lite::Tensor(dtype, in_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    for (size_t i = 0; i < n; ++i) {
      Store(input->MutableData(), i, kRealPart, dtype, ValueOf(i));
      if (IsComplex(dtype)) {
        Store(input->MutableData(), i, kImagPart, dtype, ValueOf(i + kValueCycle / 2));
      }
    }
    inputs.push_back(input);
    if (with_shape_tensor) {
      // The buffer is sized by the shape the case asks for, so the loop below cannot write past it whatever the
      // caller passes in.
      auto *shape_tensor = new lite::Tensor(kNumberTypeInt32, {static_cast<int>(out_shape.size())}, mindspore::NHWC,
                                            lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
      ASSERT_NE(shape_tensor->MutableData(), nullptr);
      for (size_t i = 0; i < out_shape.size(); ++i) {
        reinterpret_cast<int32_t *>(shape_tensor->MutableData())[i] = out_shape[i];
      }
      inputs.push_back(shape_tensor);
    }

    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, n * lite::DataTypeSize(dtype));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Reshape};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < n; ++i) {
      ASSERT_DOUBLE_EQ(Load(output->data(), i, kRealPart, dtype), ValueOf(i)) << "reshape differs at element " << i;
      if (IsComplex(dtype)) {
        ASSERT_DOUBLE_EQ(Load(output->data(), i, kImagPart, dtype), ValueOf(i + kValueCycle / 2))
          << "reshape imaginary part differs at element " << i;
      }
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

  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Reshape};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description the kernel turns down.
  void ExpectRejected(TypeId in_dtype, TypeId out_dtype, const std::vector<int> &in_shape,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(in_dtype, in_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(out_dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Reshape;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Reshape};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    EXPECT_EQ(creator(inputs, outputs, param, ctx, key), nullptr);
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Reshape, Fp32) { RunReshapeCase(kNumberTypeFloat32, {2, 3, 4}, {6, 4}, false); }
TEST_F(TestDSP_Reshape, Fp16) { RunReshapeCase(kNumberTypeFloat16, {24}, {4, 6}, false); }
TEST_F(TestDSP_Reshape, Int32) { RunReshapeCase(kNumberTypeInt32, {2, 3, 4}, {24}, false); }
TEST_F(TestDSP_Reshape, Int16) { RunReshapeCase(kNumberTypeInt16, {24}, {2, 12}, false); }
TEST_F(TestDSP_Reshape, Complex64) { RunReshapeCase(kNumberTypeComplex64, {3, 4}, {12}, false); }
// The new shape arrives as a second tensor in the form the converter emits; the device only needs the data tensor,
// but the contract has to accept that input.
TEST_F(TestDSP_Reshape, ShapeTensorForm) { RunReshapeCase(kNumberTypeFloat32, {2, 3, 4}, {6, 4}, true); }

TEST_F(TestDSP_Reshape, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_Reshape, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
// A reshape keeps the elements; a result of another count is not the same data read another way.
TEST_F(TestDSP_Reshape, ElementCountDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {24}, {12});
}
TEST_F(TestDSP_Reshape, OutputWidthDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, {24}, {24});
}
// The creator hands the kernel over without CheckSpecs while the output shape still carries -1, which is the path
// Run's own check exists for. Once the shape settles on a count the input cannot fill, Run has to turn it down rather
// than hand the device a length that writes past the buffer.
TEST_F(TestDSP_Reshape, RunRejectsSettledShapeMismatch) {
  InitDSPRuntime();
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  ASSERT_NE(param, nullptr);
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_Reshape;

  std::vector<lite::Tensor *> inputs = {
    new lite::Tensor(kNumberTypeFloat32, {24}, mindspore::NHWC, lite::Category::CONST_TENSOR)};
  std::vector<lite::Tensor *> outputs = {
    new lite::Tensor(kNumberTypeFloat32, {2, -1}, mindspore::NHWC, lite::Category::CONST_TENSOR)};

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Reshape};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, param, ctx, key);
  ASSERT_NE(kernel, nullptr) << "the -1 shape is what lets the creator skip its check";

  // The shape settles on 12 elements while the input holds 24.
  outputs.front()->set_shape({12});
  EXPECT_EQ(kernel->Run(), RET_ERROR);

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
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
