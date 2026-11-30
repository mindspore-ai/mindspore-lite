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
#include <limits>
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
constexpr int kLength = 1000;

OpParameter *CreateParam() {
  auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_IsFinite;
  return param;
}

void FillInputAndExpected(void *data, std::vector<bool> *expected, TypeId dtype) {
  expected->resize(kLength);
  switch (dtype) {
    case kNumberTypeFloat32: {
      auto *p = reinterpret_cast<float *>(data);
      for (int i = 0; i < kLength; ++i) {
        p[i] = static_cast<float>(i % 21 - 10) * 0.5f;
        (*expected)[i] = true;
      }
      p[2] = std::numeric_limits<float>::infinity();
      p[3] = -std::numeric_limits<float>::infinity();
      p[4] = std::numeric_limits<float>::quiet_NaN();
      (*expected)[2] = (*expected)[3] = (*expected)[4] = false;
      break;
    }
    case kNumberTypeFloat16: {
      auto *p = reinterpret_cast<uint16_t *>(data);
      for (int i = 0; i < kLength; ++i) {
        p[i] = Fp32ToFp16(static_cast<float>(i % 21 - 10) * 0.5f);
        (*expected)[i] = true;
      }
      p[2] = 0xfc00;
      p[3] = 0x7c00;
      p[4] = 0x7fff;
      (*expected)[2] = (*expected)[3] = (*expected)[4] = false;
      break;
    }
    case kNumberTypeInt16: {
      auto *p = reinterpret_cast<int16_t *>(data);
      for (int i = 0; i < kLength; ++i) {
        p[i] = static_cast<int16_t>(i - kLength / 2);
        (*expected)[i] = true;
      }
      break;
    }
    case kNumberTypeInt32: {
      auto *p = reinterpret_cast<int32_t *>(data);
      for (int i = 0; i < kLength; ++i) {
        p[i] = i - kLength / 2;
        (*expected)[i] = true;
      }
      break;
    }
    case kNumberTypeComplex64: {
      auto *p = reinterpret_cast<float *>(data);
      for (int i = 0; i < kLength; ++i) {
        p[i * 2] = static_cast<float>(i % 11);
        p[i * 2 + 1] = static_cast<float>(i % 7);
        (*expected)[i] = true;
      }
      p[1 * 2] = std::numeric_limits<float>::infinity();
      (*expected)[1] = false;
      p[3 * 2 + 1] = std::numeric_limits<float>::quiet_NaN();
      (*expected)[3] = false;
      break;
    }
    default:
      ADD_FAILURE() << "unsupported dtype in FillInputAndExpected: " << static_cast<int>(dtype);
      break;
  }
}
}  // namespace

class TestDSP_IsFinite : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    auto *input = new lite::Tensor(dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeBool, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<bool> expected;
    FillInputAndExpected(input->MutableData(), &expected, dtype);
    std::memset(output->MutableData(), 0, static_cast<size_t>(kLength) * sizeof(bool));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_IsFinite};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto *out_data = reinterpret_cast<bool *>(output->MutableData());
    for (int i = 0; i < kLength; ++i) {
      EXPECT_EQ(out_data[i], expected[i]) << "i=" << i << " dtype=" << static_cast<int>(dtype);
    }

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunDynamicShapeRejected() {
    InitDSPRuntime();
    auto *input = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeBool, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    output->set_shape({-1});
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_IsFinite};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_NE(kernel->Run(), lite::RET_OK);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_IsFinite, IsFinite_Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_IsFinite, IsFinite_Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_IsFinite, IsFinite_Int16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_IsFinite, IsFinite_Int32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_IsFinite, IsFinite_C64) { RunCase(kNumberTypeComplex64); }
TEST_F(TestDSP_IsFinite, IsFinite_DynamicShapeRejected) { RunDynamicShapeRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
