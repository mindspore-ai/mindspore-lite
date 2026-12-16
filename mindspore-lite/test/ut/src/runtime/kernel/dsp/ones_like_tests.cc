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
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// A tensor of two rows of six: the result is one in every element, whatever the input held.
constexpr int kRows = 2;
constexpr int kCols = 6;
constexpr int kLength = kRows * kCols;
// Another geometry holding the same number of elements: the result keeps the shape, not just the count.
constexpr int kOtherRows = 3;
constexpr int kOtherCols = 4;
}  // namespace

class TestDSP_OnesLike : public DSPCommonTest {
 public:
  // One fill: the input is poisoned so that a kernel that copies it instead of writing ones cannot pass.
  void RunOnesLikeCase(TypeId dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_OnesLike;

    auto *input = new lite::Tensor(dtype, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    (void)memset(input->MutableData(), 0x5a, static_cast<size_t>(kLength) * lite::DataTypeSize(dtype));
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    (void)memset(output->MutableData(), 0, static_cast<size_t>(kLength) * lite::DataTypeSize(dtype));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_OnesLike};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *data = output->data();
    for (int64_t i = 0; i < kLength; ++i) {
      float got = 0.0f;
      if (dtype == kNumberTypeFloat32) {
        got = reinterpret_cast<const float *>(data)[i];
      } else if (dtype == kNumberTypeInt32) {
        got = static_cast<float>(reinterpret_cast<const int32_t *>(data)[i]);
      } else {
        got = Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[i]);
      }
      ASSERT_EQ(got, 1.0f) << "ones_like element " << i;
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

  // A description the kernel turns down. The tensors are built as the case names them and never filled.
  void ExpectRejected(TypeId dtype, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_OnesLike;

    inputs.push_back(new lite::Tensor(dtype, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_OnesLike};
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
};

TEST_F(TestDSP_OnesLike, Fp32) { RunOnesLikeCase(kNumberTypeFloat32); }
TEST_F(TestDSP_OnesLike, Fp16) { RunOnesLikeCase(kNumberTypeFloat16); }
TEST_F(TestDSP_OnesLike, Int32) { RunOnesLikeCase(kNumberTypeInt32); }
// The result keeps the shape of its input, so an output of another element count is not its result.
TEST_F(TestDSP_OnesLike, OutputElementsAreRejected) { ExpectRejected(kNumberTypeFloat32, {kRows, kCols - 1}); }
// The same count in another geometry is not the input's result either; the shapes are compared, not the counts.
TEST_F(TestDSP_OnesLike, OutputShapeDiffersIsRejected) { ExpectRejected(kNumberTypeFloat32, {kOtherRows, kOtherCols}); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
