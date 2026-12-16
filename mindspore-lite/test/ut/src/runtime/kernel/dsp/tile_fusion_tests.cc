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
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/tile_parameter.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr uint8_t kOutputSentinel = 0xAB;

size_t ElementCount(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

std::vector<size_t> ComputeStrides(const std::vector<int> &shape) {
  std::vector<size_t> strides(shape.size(), 1);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * static_cast<size_t>(shape[i + 1]);
  }
  return strides;
}

std::vector<int> ResolveAxes(int multiple_count, const std::vector<int> &dims) {
  if (!dims.empty()) return dims;
  std::vector<int> axes(multiple_count);
  std::iota(axes.begin(), axes.end(), 0);
  return axes;
}

std::vector<int> ExpectedShape(const std::vector<int> &input_shape, const std::vector<int> &multiples,
                               const std::vector<int> &dims) {
  auto output_shape = input_shape;
  const auto axes = ResolveAxes(static_cast<int>(multiples.size()), dims);
  for (size_t i = 0; i < axes.size(); ++i) {
    output_shape[axes[i]] *= multiples[i];
  }
  return output_shape;
}

TileParameter *CreateParam(const std::vector<int> &dims = {}) {
  auto *param = static_cast<TileParameter *>(malloc(sizeof(TileParameter)));
  if (param == nullptr) return nullptr;
  std::memset(param, 0, sizeof(TileParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TileFusion;
  param->dims_size_ = dims.size();
  for (size_t i = 0; i < dims.size(); ++i) {
    param->dims_[i] = dims[i];
  }
  return param;
}

void FillInput(void *buffer, size_t elem_size, size_t count) {
  auto *bytes = reinterpret_cast<uint8_t *>(buffer);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t element_id = static_cast<uint64_t>(i) + 1;
    for (size_t byte = 0; byte < elem_size; ++byte) {
      bytes[i * elem_size + byte] = static_cast<uint8_t>(element_id >> (byte * 8));
    }
  }
}

std::vector<uint8_t> BuildExpected(const void *input, const std::vector<int> &input_shape,
                                   const std::vector<int> &output_shape, size_t elem_size) {
  const auto input_strides = ComputeStrides(input_shape);
  const auto output_strides = ComputeStrides(output_shape);
  const auto *src = reinterpret_cast<const uint8_t *>(input);
  std::vector<uint8_t> expected(ElementCount(output_shape) * elem_size);
  for (size_t i = 0; i < ElementCount(output_shape); ++i) {
    size_t remaining = i;
    size_t input_index = 0;
    for (size_t axis = 0; axis < output_shape.size(); ++axis) {
      const size_t coord = remaining / output_strides[axis];
      remaining %= output_strides[axis];
      input_index += (coord % static_cast<size_t>(input_shape[axis])) * input_strides[axis];
    }
    std::memcpy(expected.data() + i * elem_size, src + input_index * elem_size, elem_size);
  }
  return expected;
}

void ReleaseKernel(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_TileFusion : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, const std::vector<int> &input_shape, const std::vector<int> &multiples,
               const std::vector<int> &dims = {}, bool defer_multiples_data = false) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    const auto output_shape = ExpectedShape(input_shape, multiples, dims);
    const size_t elem_size = lite::DataTypeSize(dtype);
    auto *input = new lite::Tensor(dtype, input_shape, NHWC, lite::Category::CONST_TENSOR);
    auto *multiple_tensor =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(multiples.size())}, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    const auto fill_multiples = [&]() {
      auto *multiple_data = reinterpret_cast<int32_t *>(multiple_tensor->MutableData());
      for (size_t i = 0; i < multiples.size(); ++i) {
        multiple_data[i] = multiples[i];
      }
    };
    if (!defer_multiples_data) {
      ASSERT_EQ(lite::RET_OK, multiple_tensor->MallocData(allocator_));
      fill_multiples();
    }
    FillInput(input->MutableData(), elem_size, ElementCount(input_shape));
    const auto expected = BuildExpected(input->MutableData(), input_shape, output_shape, elem_size);
    std::memset(output->MutableData(), kOutputSentinel, expected.size());

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(dims);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TileFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, multiple_tensor}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    if (defer_multiples_data) {
      ASSERT_EQ(lite::RET_OK, multiple_tensor->MallocData(allocator_));
      fill_multiples();
    }
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(output->MutableData(), expected.data(), expected.size()));
    ReleaseKernel(kernel, {input, multiple_tensor, output}, ctx);
    UninitDSPRuntime();
  }

  void ExpectRejected(TypeId dtype, const std::vector<int> &input_shape, const std::vector<int> &multiples,
                      const std::vector<int> &output_shape, const std::vector<int> &dims = {},
                      TypeId output_dtype = kTypeUnknown) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    const TypeId out_dtype = output_dtype == kTypeUnknown ? dtype : output_dtype;
    auto *input = new lite::Tensor(dtype, input_shape, NHWC, lite::Category::CONST_TENSOR);
    auto *multiple_tensor =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(multiples.size())}, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(out_dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, multiple_tensor->MallocData(allocator_));
    auto *multiple_data = reinterpret_cast<int32_t *>(multiple_tensor->MutableData());
    for (size_t i = 0; i < multiples.size(); ++i) {
      multiple_data[i] = multiples[i];
    }
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(dims);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TileFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    if (creator == nullptr) {
      free(param);
      ReleaseKernel(nullptr, {input, multiple_tensor, output}, ctx);
      UninitDSPRuntime();
      return;
    }
    auto *kernel = creator({input, multiple_tensor}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseKernel(kernel, {input, multiple_tensor, output}, ctx);
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_TileFusion, Fp32_TwoDims) { RunCase(kNumberTypeFloat32, {2, 3}, {2, 3}); }
TEST_F(TestDSP_TileFusion, Fp16_OneDim) { RunCase(kNumberTypeFloat16, {2, 3}, {1, 2}); }
TEST_F(TestDSP_TileFusion, I16_Axis0) { RunCase(kNumberTypeInt16, {3, 4}, {2, 1}); }
TEST_F(TestDSP_TileFusion, I32_Rank3) { RunCase(kNumberTypeInt32, {2, 2, 3}, {1, 2, 3}); }
TEST_F(TestDSP_TileFusion, Fp32_PartialAxes) { RunCase(kNumberTypeFloat32, {2, 3, 4}, {2, 3}); }
TEST_F(TestDSP_TileFusion, Fp32_RuntimeMultiples) { RunCase(kNumberTypeFloat32, {2, 3}, {2, 3}, {}, true); }
TEST_F(TestDSP_TileFusion, C64_TwoDims) { RunCase(kNumberTypeComplex64, {2, 2}, {2, 2}); }
TEST_F(TestDSP_TileFusion, Fp32_Identity) { RunCase(kNumberTypeFloat32, {2, 3}, {1, 1}); }
TEST_F(TestDSP_TileFusion, Fp32_CustomDims) { RunCase(kNumberTypeFloat32, {2, 3}, {2, 2}, {1, 0}); }
TEST_F(TestDSP_TileFusion, ZeroMultipleRejected) { ExpectRejected(kNumberTypeFloat32, {2, 3}, {0, 2}, {2, 6}); }
TEST_F(TestDSP_TileFusion, TooManyMultiplesRejected) { ExpectRejected(kNumberTypeFloat32, {2, 3}, {2, 2, 2}, {2, 3}); }
TEST_F(TestDSP_TileFusion, DuplicateDimsRejected) {
  ExpectRejected(kNumberTypeFloat32, {2, 3}, {2, 2}, {4, 3}, {0, 0});
}
TEST_F(TestDSP_TileFusion, DimsCountMismatchRejected) {
  ExpectRejected(kNumberTypeFloat32, {2, 3, 4}, {2, 3}, {4, 9, 4}, {0, 1, 2});
}
TEST_F(TestDSP_TileFusion, DimsOutOfRangeRejected) { ExpectRejected(kNumberTypeFloat32, {2, 3}, {2}, {4, 3}, {2}); }
TEST_F(TestDSP_TileFusion, NegativeDimsRejected) {
  ExpectRejected(kNumberTypeFloat32, {2, 3}, {2, 2}, {4, 3}, {-1, 0});
}
TEST_F(TestDSP_TileFusion, OutputShapeMismatchRejected) { ExpectRejected(kNumberTypeFloat32, {2, 3}, {2, 3}, {2, 3}); }
TEST_F(TestDSP_TileFusion, OutputDtypeMismatchRejected) {
  ExpectRejected(kNumberTypeFloat32, {2, 3}, {2, 3}, {4, 9}, {}, kNumberTypeFloat16);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
