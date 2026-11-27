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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
// Benchmarks follow the CPU nnacl Erf test: fixed standard erf values at 0, +/-1, +/-2, +/-3.
const std::vector<float> kInputs = {0.0f, 1.0f,  -1.0f, 2.0f,  -2.0f, 3.0f,  -3.0f,
                                    0.5f, -0.5f, 4.0f,  -4.0f, 5.0f,  -5.0f, 0.25f};
const std::vector<float> kBenchmark = {0.0f,      0.842701f,  -0.842701f, 0.995322f, -0.995322f, 0.999978f, -0.999978f,
                                       0.520500f, -0.520500f, 1.0f,       -1.0f,     1.0f,       -1.0f,     0.276326f};
constexpr float kFp32Tol = 1e-4f;
constexpr float kFp16Tol = 2e-2f;

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_Erf;
  return param;
}
}  // namespace

class TestDSP_Erf : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    const int length = static_cast<int>(kInputs.size());
    const std::vector<int> shape = {length};
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    for (int i = 0; i < length; ++i) {
      if (dtype == kNumberTypeFloat16) {
        reinterpret_cast<uint16_t *>(input->MutableData())[i] = Fp32ToFp16(kInputs[i]);
      } else {
        reinterpret_cast<float *>(input->MutableData())[i] = kInputs[i];
      }
    }
    std::memset(output->MutableData(), 0, static_cast<size_t>(length) * lite::DataTypeSize(dtype));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Erf};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kFp16Tol : kFp32Tol;
    for (int i = 0; i < length; ++i) {
      float expected = kBenchmark[i];
      float actual = 0.0f;
      if (dtype == kNumberTypeFloat16) {
        const auto stored_x = Fp16ToFp32(reinterpret_cast<const uint16_t *>(input->data())[i]);
        expected = std::erf(stored_x);
        actual = Fp16ToFp32(reinterpret_cast<const uint16_t *>(output->data())[i]);
      } else {
        actual = reinterpret_cast<const float *>(output->data())[i];
      }
      EXPECT_LE(std::fabs(actual - expected), tol) << "i=" << i << " x=" << kInputs[i];
    }

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunDtypeMismatchRejected() {
    InitDSPRuntime();
    const std::vector<int> shape = {static_cast<int>(kInputs.size())};
    auto *input = new lite::Tensor(kNumberTypeFloat16, shape, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat16, NHWC, schema::PrimitiveType_Erf};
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

  void RunDynamicShapeMismatchRejected() {
    InitDSPRuntime();
    const std::vector<int> shape = {static_cast<int>(kInputs.size())};
    auto *input = new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    output->set_shape({-1});  // Creator skips CheckSpecs; Run must still reject the mismatch.
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Erf};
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

  void RunNullDataRejected() {
    InitDSPRuntime();
    const std::vector<int> shape = {static_cast<int>(kInputs.size())};
    auto *input = new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    // Output data is intentionally not allocated: CheckSpecs is a scheduling-time check and does
    // not cover data pointers, so Run must reject a null output buffer through CheckRunPreconditions.
    ASSERT_EQ(output->data(), nullptr);
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Erf};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Erf, Erf_Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_Erf, Erf_Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_Erf, Erf_NullDataRejected) { RunNullDataRejected(); }
TEST_F(TestDSP_Erf, Erf_DtypeMismatchRejected) { RunDtypeMismatchRejected(); }
TEST_F(TestDSP_Erf, Erf_DynamicShapeMismatchRejected) { RunDynamicShapeMismatchRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
