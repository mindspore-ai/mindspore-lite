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
#include "nnacl_c/random_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kLength = 1024;
constexpr int kSeed = 1234;
constexpr int kSeed2 = 5678;
constexpr int kNegativeSeed = -1;

OpParameter *CreateParam(int seed, int seed2) {
  auto *param = reinterpret_cast<RandomParam *>(malloc(sizeof(RandomParam)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(RandomParam));
  param->op_parameter_.type_ = schema::PrimitiveType_UniformReal;
  param->seed_ = seed;
  param->seed2_ = seed2;
  return reinterpret_cast<OpParameter *>(param);
}
}  // namespace

class TestDSP_UniformReal : public DSPCommonTest {
 public:
  void RunCase(TypeId output_dtype) {
    InitDSPRuntime();
    auto *shape_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = kLength;

    auto *output = new lite::Tensor(output_dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::memset(output->MutableData(), 0, static_cast<size_t>(kLength) * lite::DataTypeSize(output_dtype));

    auto *param = CreateParam(kSeed, kSeed2);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_UniformReal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape_tensor}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kLength; ++i) {
      const float value = output_dtype == kNumberTypeFloat16
                            ? Fp16ToFp32(reinterpret_cast<uint16_t *>(output->MutableData())[i])
                            : reinterpret_cast<float *>(output->MutableData())[i];
      EXPECT_GE(value, 0.0f) << "i=" << i;
      if (output_dtype == kNumberTypeFloat16) {
        EXPECT_LE(value, 1.0f) << "i=" << i;
      } else {
        EXPECT_LT(value, 1.0f) << "i=" << i;
      }
    }

    delete kernel;
    delete shape_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunDeterminismCase() {
    InitDSPRuntime();
    auto *shape_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = kLength;

    auto *out1 = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *out2 = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, out1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, out2->MallocData(allocator_));

    auto *param = CreateParam(kSeed, kSeed2);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_UniformReal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape_tensor}, {out1}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    delete kernel;

    // Second kernel with the same seed must produce the same output.
    auto *kernel2 = creator({shape_tensor}, {out2}, CreateParam(kSeed, kSeed2), ctx, key);
    ASSERT_NE(kernel2, nullptr);
    ASSERT_EQ(kernel2->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(out1->MutableData(), out2->MutableData(), kLength * sizeof(float)));

    delete kernel2;
    delete shape_tensor;
    delete out1;
    delete out2;
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectRejected(int seed, int seed2) {
    InitDSPRuntime();
    auto *shape_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = kLength;
    auto *output = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));

    auto *param = CreateParam(seed, seed2);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_UniformReal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape_tensor}, {output}, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete shape_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_UniformReal, UniformReal_Range_Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_UniformReal, UniformReal_Range_Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_UniformReal, UniformReal_Determinism) { RunDeterminismCase(); }
TEST_F(TestDSP_UniformReal, UniformReal_NegativeSeedRejected) { ExpectRejected(kNegativeSeed, kSeed2); }
TEST_F(TestDSP_UniformReal, UniformReal_ZeroSeedRejected) { ExpectRejected(0, kSeed2); }
TEST_F(TestDSP_UniformReal, UniformReal_ZeroSeed2Rejected) { ExpectRejected(kSeed, 0); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
