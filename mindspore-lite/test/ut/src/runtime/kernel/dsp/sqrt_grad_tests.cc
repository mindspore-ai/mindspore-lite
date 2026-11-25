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
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/arithmetic_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kLength = 64;
constexpr float kTolFp32 = 1e-4f;
constexpr float kTolFp16 = 1e-2f;

float Read(const void *data, TypeId dtype) {
  return dtype == kNumberTypeFloat16 ? Fp16ToFp32(*reinterpret_cast<const uint16_t *>(data))
                                     : *reinterpret_cast<const float *>(data);
}

float Reference(float y, float dy) { return dy / (2.0f * y); }
}  // namespace

class TestDSP_SqrtGrad : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    auto *y_tensor = new lite::Tensor(dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dy_tensor = new lite::Tensor(dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dx_tensor = new lite::Tensor(dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, y_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dy_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dx_tensor->MallocData(allocator_));

    const size_t elem_size = lite::DataTypeSize(dtype);
    std::vector<float> y_values(kLength);
    std::vector<float> dy_values(kLength);
    for (int i = 0; i < kLength; ++i) {
      y_values[i] = 0.5f + static_cast<float>(i % 16) * 0.25f;  // strictly positive
      dy_values[i] = static_cast<float>(i % 9 - 4) * 0.5f;
      if (dtype == kNumberTypeFloat16) {
        reinterpret_cast<uint16_t *>(y_tensor->MutableData())[i] = Fp32ToFp16(y_values[i]);
        reinterpret_cast<uint16_t *>(dy_tensor->MutableData())[i] = Fp32ToFp16(dy_values[i]);
      } else {
        reinterpret_cast<float *>(y_tensor->MutableData())[i] = y_values[i];
        reinterpret_cast<float *>(dy_tensor->MutableData())[i] = dy_values[i];
      }
    }
    std::memset(dx_tensor->MutableData(), 0, static_cast<size_t>(kLength) * elem_size);

    auto *param = reinterpret_cast<ArithmeticParameter *>(malloc(sizeof(ArithmeticParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(ArithmeticParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SqrtGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SqrtGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({y_tensor, dy_tensor}, {dx_tensor}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
    for (int i = 0; i < kLength; ++i) {
      const float want = dtype == kNumberTypeFloat16 ? Fp16ToFp32(Fp32ToFp16(Reference(y_values[i], dy_values[i])))
                                                     : Reference(y_values[i], dy_values[i]);
      const auto *out_ptr = reinterpret_cast<const uint8_t *>(dx_tensor->MutableData()) + i * elem_size;
      EXPECT_LE(std::fabs(Read(out_ptr, dtype) - want), tol) << "i=" << i;
    }

    delete kernel;
    delete y_tensor;
    delete dy_tensor;
    delete dx_tensor;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunDynamicShapeRejected() {
    InitDSPRuntime();
    auto *y = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dy = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *dx = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, y->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, dx->MallocData(allocator_));
    dx->set_shape({-1});
    auto *param = reinterpret_cast<ArithmeticParameter *>(malloc(sizeof(ArithmeticParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(ArithmeticParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SqrtGrad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SqrtGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({y, dy}, {dx}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_NE(kernel->Run(), lite::RET_OK);

    delete kernel;
    delete y;
    delete dy;
    delete dx;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SqrtGrad, SqrtGrad_Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_SqrtGrad, SqrtGrad_Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_SqrtGrad, SqrtGrad_DynamicShapeElementMismatchRejected) { RunDynamicShapeRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
