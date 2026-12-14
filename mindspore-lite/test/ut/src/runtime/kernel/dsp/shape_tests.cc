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
// Two planes of three rows of four units: the shape has three different extents, so a copy of one number or of the
// wrong order cannot pass.
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
constexpr int kDim2 = 4;
constexpr int kUnitExtent = 1;
constexpr int kEmptyExtent = 0;
// The device carries at most eight axes, so nine is one past the limit.
constexpr size_t kMaxRankPlusOne = 9;
}  // namespace

class TestDSP_Shape : public DSPCommonTest {
 public:
  // One pass: the output carries the extents of the operand, in order.
  void RunCase(TypeId dtype, const std::vector<int> &shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Shape;

    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    inputs.push_back(input);

    auto *output =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(shape.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_Shape};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *values = reinterpret_cast<const int32_t *>(output->data());
    ASSERT_NE(values, nullptr);
    for (size_t i = 0; i < shape.size(); ++i) {
      ASSERT_EQ(values[i], shape[i]) << "shape differs at axis " << i;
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
  void ExpectRejected(const std::vector<int> &shape, TypeId out_dtype, int out_count) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_Shape;

    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(out_dtype, {out_count}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_Shape};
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

TEST_F(TestDSP_Shape, Fp32) { RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}); }
// The width of the operand does not matter: only its extents are written out.
TEST_F(TestDSP_Shape, Int32) { RunCase(kNumberTypeInt32, {kDim0, kDim1, kDim2}); }
TEST_F(TestDSP_Shape, Rank1) { RunCase(kNumberTypeFloat32, {kDim1}); }
// The shape is written as int32 values.
TEST_F(TestDSP_Shape, OutputDtypeIsRejected) { ExpectRejected({kDim0, kDim1, kDim2}, kNumberTypeFloat32, 3); }
// One value per axis.
TEST_F(TestDSP_Shape, OutputCountIsRejected) { ExpectRejected({kDim0, kDim1, kDim2}, kNumberTypeInt32, 2); }
// The device carries at most eight axes.
TEST_F(TestDSP_Shape, RankBeyondLimitIsRejected) {
  ExpectRejected(
    {kUnitExtent, kUnitExtent, kUnitExtent, kUnitExtent, kUnitExtent, kUnitExtent, kUnitExtent, kUnitExtent, kDim0},
    kNumberTypeInt32, static_cast<int>(kMaxRankPlusOne));
}
// An empty axis has no length to write out.
TEST_F(TestDSP_Shape, NonPositiveExtentIsRejected) {
  ExpectRejected({kDim0, kEmptyExtent, kDim2}, kNumberTypeInt32, 3);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
