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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_Size;
  return param;
}
}  // namespace

class TestDSP_Size : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, const std::vector<int> &shape, int expected) {
    InitDSPRuntime();
    auto *input = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::memset(output->MutableData(), 0, sizeof(int32_t));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Size};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    EXPECT_EQ(reinterpret_cast<const int32_t *>(output->data())[0], expected);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunNullDataRejected() {
    InitDSPRuntime();
    auto *input = new lite::Tensor(kNumberTypeInt32, {2, 3}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(output->data(), nullptr);
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_Size};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Size, Size_Int16_Rank3) { RunCase(kNumberTypeInt16, {2, 3, 4}, 24); }
TEST_F(TestDSP_Size, Size_Int32_Rank4) { RunCase(kNumberTypeInt32, {2, 3, 4, 5}, 120); }
TEST_F(TestDSP_Size, Size_Fp32_Rank2) { RunCase(kNumberTypeFloat32, {10, 10}, 100); }
TEST_F(TestDSP_Size, Size_Fp16_Rank1) { RunCase(kNumberTypeFloat16, {1024}, 1024); }
TEST_F(TestDSP_Size, Size_C64_Rank2) { RunCase(kNumberTypeComplex64, {3, 7}, 21); }
TEST_F(TestDSP_Size, Size_UnsupportedDtypeRejected) {
  InitDSPRuntime();
  auto *input = new lite::Tensor(kNumberTypeUInt8, {2, 3}, mindspore::NHWC, lite::Category::CONST_TENSOR);
  auto *output = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeUInt8, NHWC, schema::PrimitiveType_Size};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  // uint8 is not registered on DSP, so no creator exists for this dtype.
  EXPECT_EQ(creator, nullptr);

  delete input;
  delete output;
  delete ctx;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Size, Size_NullDataRejected) { RunNullDataRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
