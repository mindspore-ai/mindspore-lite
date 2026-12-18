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
constexpr int kLength = 100;

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_InvertPermutation;
  return param;
}

int ReadValue(TypeId dtype, const void *data, int index) {
  if (dtype == kNumberTypeInt16) {
    return reinterpret_cast<const int16_t *>(data)[index];
  }
  return reinterpret_cast<const int32_t *>(data)[index];
}

void WriteValue(TypeId dtype, void *data, int index, int value) {
  if (dtype == kNumberTypeInt16) {
    reinterpret_cast<int16_t *>(data)[index] = static_cast<int16_t>(value);
  } else {
    reinterpret_cast<int32_t *>(data)[index] = static_cast<int32_t>(value);
  }
}
}  // namespace

class TestDSP_InvertPermutation : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    auto *input = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<int> perm(kLength);
    for (int i = 0; i < kLength; ++i) {
      perm[i] = i;
    }
    // Rotate right by one: inverse(perm) != perm, so a copy implementation cannot pass.
    const int last = perm[kLength - 1];
    for (int i = kLength - 1; i > 0; --i) {
      perm[i] = perm[i - 1];
    }
    perm[0] = last;
    for (int i = 0; i < kLength; ++i) {
      WriteValue(dtype, input->MutableData(), i, perm[i]);
    }
    std::memset(output->MutableData(), 0, static_cast<size_t>(kLength) * lite::DataTypeSize(dtype));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_InvertPermutation};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      EXPECT_EQ(ReadValue(dtype, output->data(), perm[i]), i) << "i=" << i;
    }

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunNullDataRejected() {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    auto *input = new lite::Tensor(kNumberTypeInt32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeInt32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(output->data(), nullptr);
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC,
                             schema::PrimitiveType_InvertPermutation};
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

  // A permutation entry outside [0, length) would drive the device scatter out
  // of the output buffer; the kernel must reject it instead of succeeding.
  void RunOutOfRangeValueRejected() {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    auto *input = new lite::Tensor(kNumberTypeInt32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeInt32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    for (int i = 0; i < kLength; ++i) {
      WriteValue(kNumberTypeInt32, input->MutableData(), i, i);
    }
    std::memset(output->MutableData(), 0, static_cast<size_t>(kLength) * sizeof(int32_t));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC,
                             schema::PrimitiveType_InvertPermutation};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    WriteValue(kNumberTypeInt32, input->data(), 0, kLength);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_InvertPermutation, InvertPermutation_Int32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_InvertPermutation, InvertPermutation_Int16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_InvertPermutation, InvertPermutation_NullDataRejected) { RunNullDataRejected(); }
TEST_F(TestDSP_InvertPermutation, InvertPermutation_OutOfRangeValueRejected) { RunOutOfRangeValueRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
