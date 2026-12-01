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
#include "src/litert/kernel_registry.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kLength = 1000;
constexpr int kMismatchLength = kLength / 2;
constexpr int kStaleFillByte = 0x3c;
constexpr size_t kComplexComponents = 2;

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_ZerosLike;
  return param;
}

lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape, const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

std::vector<uint8_t> AllZeroBytes(size_t size) { return std::vector<uint8_t>(size, 0); }
}  // namespace

class TestDSP_ZerosLike : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    auto *input = MakeTensor(dtype, shape, allocator_);
    auto *output = MakeTensor(dtype, shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(input->MutableData(), nullptr);
    ASSERT_NE(output->MutableData(), nullptr);
    (void)memset(input->MutableData(), kStaleFillByte, static_cast<size_t>(kLength) * lite::DataTypeSize(dtype));
    (void)memset(output->MutableData(), kStaleFillByte, static_cast<size_t>(kLength) * lite::DataTypeSize(dtype));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ZerosLike};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto expected = AllZeroBytes(static_cast<size_t>(kLength) * lite::DataTypeSize(dtype));
    EXPECT_EQ(std::memcmp(output->data(), expected.data(), expected.size()), 0)
      << "zeros_like mismatch, dtype=" << static_cast<int>(dtype);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectRejected(TypeId dtype, const std::vector<int> &input_shape, const std::vector<int> &output_shape) {
    InitDSPRuntime();
    auto *input = MakeTensor(dtype, input_shape, allocator_);
    auto *output = MakeTensor(dtype, output_shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ZerosLike};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_ZerosLike, Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_ZerosLike, Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_ZerosLike, Int16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_ZerosLike, Int32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_ZerosLike, C64) { RunCase(kNumberTypeComplex64); }
TEST_F(TestDSP_ZerosLike, ShapeMismatchFallsBackToCpu) {
  ExpectRejected(kNumberTypeFloat32, {kLength}, {kMismatchLength});
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
