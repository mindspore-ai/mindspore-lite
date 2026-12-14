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
// Three different extents, so a window that started on the wrong axis cannot pass.
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
constexpr int kDim2 = 4;
constexpr int32_t kBegin[] = {0, 1, 1};
constexpr int32_t kSize[] = {2, 2, 2};
// The same window, with the middle axis asking for the rest of that axis instead of naming a length.
constexpr int32_t kBeginNegativeSize[] = {0, 1, 1};
constexpr int32_t kSizeNegativeSize[] = {2, -1, 2};
constexpr int kRank = 3;
constexpr int kInputCount = kDim0 * kDim1 * kDim2;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;

float InputValue(int index) { return static_cast<float>(index) * 0.25f - 3.0f; }

float ExpectedValue(const int32_t *begin, int i0, int i1, int i2) {
  const int offset = (begin[0] + i0) * kDim1 * kDim2 + (begin[1] + i1) * kDim2 + (begin[2] + i2);
  return InputValue(offset);
}

void StoreInput(lite::Tensor *input, TypeId dtype) {
  for (int i = 0; i < kInputCount; ++i) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(input->MutableData())[i] = InputValue(i);
    } else {
      reinterpret_cast<uint16_t *>(input->MutableData())[i] = Fp32ToFp16(InputValue(i));
    }
  }
}

float LoadOutput(const lite::Tensor *output, int index, TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return reinterpret_cast<const float *>(output->data())[index];
  }
  return Fp16ToFp32(reinterpret_cast<const uint16_t *>(output->data())[index]);
}
}  // namespace

class TestDSP_SliceFusion : public DSPCommonTest {
 public:
  // One pass over the window, compared against the source positions it names.
  void RunCase(TypeId dtype, const int32_t *begin_values, const int32_t *size_values, const std::vector<int> &out_shape,
               float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SliceFusion;

    const std::vector<int> in_shape = {kDim0, kDim1, kDim2};
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    StoreInput(input, dtype);
    inputs.push_back(input);

    auto *begin = new lite::Tensor(kNumberTypeInt32, {kRank}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, begin->MallocData(allocator_));
    std::memcpy(begin->MutableData(), begin_values, sizeof(int32_t) * kRank);
    inputs.push_back(begin);

    auto *size = new lite::Tensor(kNumberTypeInt32, {kRank}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, size->MallocData(allocator_));
    std::memcpy(size->MutableData(), size_values, sizeof(int32_t) * kRank);
    inputs.push_back(size);

    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SliceFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i0 = 0; i0 < out_shape[0]; ++i0) {
      for (int i1 = 0; i1 < out_shape[1]; ++i1) {
        for (int i2 = 0; i2 < out_shape[2]; ++i2) {
          const int out_index = (i0 * out_shape[1] + i1) * out_shape[2] + i2;
          const float expected = ExpectedValue(begin_values, i0, i1, i2);
          const float got = LoadOutput(output, out_index, dtype);
          ASSERT_LE(std::fabs(got - expected), tolerance)
            << "slice differs at (" << i0 << ", " << i1 << ", " << i2 << ")";
        }
      }
    }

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

  // A description the kernel turns down. The begin and size operands carry data, so the check under test is the only
  // one that can refuse the description.
  void ExpectRejected(const std::vector<int32_t> &begin_values, const std::vector<int32_t> &size_values,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SliceFusion;

    auto *input = new lite::Tensor(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    inputs.push_back(input);

    auto *begin =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(begin_values.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, begin->MallocData(allocator_));
    std::memcpy(begin->MutableData(), begin_values.data(), sizeof(int32_t) * begin_values.size());
    inputs.push_back(begin);

    auto *size =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(size_values.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, size->MallocData(allocator_));
    std::memcpy(size->MutableData(), size_values.data(), sizeof(int32_t) * size_values.size());
    inputs.push_back(size);

    auto *output = new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SliceFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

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

TEST_F(TestDSP_SliceFusion, Fp32) {
  RunCase(kNumberTypeFloat32, kBegin, kSize, {kSize[0], kSize[1], kSize[2]}, kFp32ErrBound);
}
TEST_F(TestDSP_SliceFusion, Fp16) {
  RunCase(kNumberTypeFloat16, kBegin, kSize, {kSize[0], kSize[1], kSize[2]}, kFp16ErrBound);
}
// A negative size takes the rest of that axis: axis 1 starts at 1 on an extent of 3, so the window is two wide.
TEST_F(TestDSP_SliceFusion, NegativeSizeIsExpanded) {
  RunCase(kNumberTypeFloat32, kBeginNegativeSize, kSizeNegativeSize, {kDim0, kDim1 - kBegin[1], kSize[2]},
          kFp32ErrBound);
}
// One begin value per axis.
TEST_F(TestDSP_SliceFusion, BeginCountIsRejected) { ExpectRejected({0, 0}, {1, 1, 1}, {1, 1, 1}); }
// One size value per axis.
TEST_F(TestDSP_SliceFusion, SizeCountIsRejected) { ExpectRejected({0, 0, 0}, {1, 1}, {1, 1, 1}); }
// A start outside its axis names no window.
TEST_F(TestDSP_SliceFusion, BeginBeyondAxisIsRejected) { ExpectRejected({kDim0, 0, 0}, {1, 1, 1}, {1, 1, 1}); }
// A window that runs past the end of its axis is refused even though the axes before it fit.
TEST_F(TestDSP_SliceFusion, WindowBeyondAxisIsRejected) {
  ExpectRejected({0, 0, 0}, {kDim0, kDim1 + 1, 1}, {kDim0, kDim1 + 1, 1});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
