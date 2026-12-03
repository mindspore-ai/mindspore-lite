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
constexpr int kOutN = 2;
constexpr int kOutH = 2;
constexpr int kOutW = 2;
constexpr int kOutElems = kOutN * kOutH * kOutW;

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_Select;
  return param;
}

float ToFloat(TypeId dtype, const void *data, int index) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
  }
  if (dtype == kNumberTypeInt32) {
    return static_cast<float>(reinterpret_cast<const int32_t *>(data)[index]);
  }
  if (dtype == kNumberTypeInt16) {
    return static_cast<float>(reinterpret_cast<const int16_t *>(data)[index]);
  }
  return reinterpret_cast<const float *>(data)[index];
}

void StoreValue(TypeId dtype, void *data, int index, float value) {
  if (dtype == kNumberTypeFloat16) {
    reinterpret_cast<uint16_t *>(data)[index] = Fp32ToFp16(value);
  } else if (dtype == kNumberTypeInt32) {
    reinterpret_cast<int32_t *>(data)[index] = static_cast<int32_t>(value);
  } else if (dtype == kNumberTypeInt16) {
    reinterpret_cast<int16_t *>(data)[index] = static_cast<int16_t>(value);
  } else {
    reinterpret_cast<float *>(data)[index] = value;
  }
}

void StoreComplex(void *data, int index, float value) {
  auto *p = reinterpret_cast<float *>(data);
  p[index * 2] = value;
  p[index * 2 + 1] = value * 0.5f;
}

float ReadComplex(const void *data, int index) {
  const auto *p = reinterpret_cast<const float *>(data);
  return p[index * 2];
}

void FillData(TypeId dtype, void *input0, void *input1, int count) {
  for (int i = 0; i < count; ++i) {
    if (dtype == kNumberTypeComplex64) {
      StoreComplex(input0, i, static_cast<float>(i + 1));
      StoreComplex(input1, i, static_cast<float>(-(i + 10)));
    } else {
      StoreValue(dtype, input0, i, static_cast<float>(i + 1));
      StoreValue(dtype, input1, i, static_cast<float>(-(i + 10)));
    }
  }
}

void VerifyOutput(TypeId dtype, const void *output, bool broadcast) {
  for (int n = 0; n < kOutN; ++n) {
    for (int h = 0; h < kOutH; ++h) {
      for (int w = 0; w < kOutW; ++w) {
        const int out_idx = (n * kOutH + h) * kOutW + w;
        const int data_idx = broadcast ? h : out_idx;
        const bool cond = broadcast ? (n % 2 == 0) : (out_idx % 2 == 0);
        const float expected = cond ? static_cast<float>(data_idx + 1) : static_cast<float>(-(data_idx + 10));
        const float actual =
          dtype == kNumberTypeComplex64 ? ReadComplex(output, out_idx) : ToFloat(dtype, output, out_idx);
        EXPECT_EQ(actual, expected) << "idx=" << out_idx;
      }
    }
  }
}
}  // namespace

class TestDSP_Select : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, bool broadcast) {
    InitDSPRuntime();
    const std::vector<int> out_shape = {kOutN, kOutH, kOutW};
    const std::vector<int> data_shape = broadcast ? std::vector<int>{1, kOutH, 1} : out_shape;
    const std::vector<int> cond_shape = broadcast ? std::vector<int>{kOutN, 1, 1} : out_shape;
    const int data_elems = data_shape[0] * data_shape[1] * data_shape[2];
    const int cond_elems = cond_shape[0] * cond_shape[1] * cond_shape[2];

    auto *condition = new lite::Tensor(kNumberTypeBool, cond_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *input0 = new lite::Tensor(dtype, data_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *input1 = new lite::Tensor(dtype, data_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, condition->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, input0->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, input1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));

    auto *cond_data = reinterpret_cast<bool *>(condition->MutableData());
    for (int i = 0; i < cond_elems; ++i) {
      cond_data[i] = (i % 2 == 0);
    }
    FillData(dtype, input0->MutableData(), input1->MutableData(), data_elems);
    std::memset(output->MutableData(), 0, static_cast<size_t>(kOutElems) * lite::DataTypeSize(dtype));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeBool, NHWC, schema::PrimitiveType_Select};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({condition, input0, input1}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    VerifyOutput(dtype, output->data(), broadcast);

    delete kernel;
    delete condition;
    delete input0;
    delete input1;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Select, Select_Fp32) { RunCase(kNumberTypeFloat32, false); }
TEST_F(TestDSP_Select, Select_Fp16) { RunCase(kNumberTypeFloat16, false); }
TEST_F(TestDSP_Select, Select_Int32) { RunCase(kNumberTypeInt32, false); }
TEST_F(TestDSP_Select, Select_Int16) { RunCase(kNumberTypeInt16, false); }
TEST_F(TestDSP_Select, Select_C64) { RunCase(kNumberTypeComplex64, false); }
TEST_F(TestDSP_Select, Select_Fp32_Broadcast) { RunCase(kNumberTypeFloat32, true); }
TEST_F(TestDSP_Select, Select_Int16_Broadcast) { RunCase(kNumberTypeInt16, true); }
TEST_F(TestDSP_Select, Select_Fp16_Broadcast) { RunCase(kNumberTypeFloat16, true); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
