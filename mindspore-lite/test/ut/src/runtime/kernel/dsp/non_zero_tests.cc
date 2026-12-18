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

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kShape0 = 4;
constexpr int kShape1 = 2;
constexpr int kShape2 = 2;
constexpr int kLength = kShape0 * kShape1 * kShape2;
constexpr int kRank = 3;
constexpr int kOutRows = kLength;
const std::vector<int> kShape = {kShape0, kShape1, kShape2};
const std::vector<int> kStrides = {kShape1 * kShape2, kShape2, 1};

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_NonZero;
  return param;
}

void StoreValue(TypeId dtype, void *data, int index, float value) {
  switch (dtype) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(data)[index] = Fp32ToFp16(value);
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(data)[index] = static_cast<int16_t>(value);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(data)[index] = static_cast<int32_t>(value);
      break;
    case kNumberTypeComplex64: {
      auto *p = reinterpret_cast<float *>(data);
      p[index * 2] = value;
      p[index * 2 + 1] = value * 0.5f;
      break;
    }
    default:
      reinterpret_cast<float *>(data)[index] = value;
      break;
  }
}
}  // namespace

class TestDSP_NonZero : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> out_shape = {kOutRows, kRank};
    auto *input = new lite::Tensor(dtype, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeInt32, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<float> values(kLength);
    for (int i = 0; i < kLength; ++i) {
      // Only every third element is zero; the rest are non-zero.
      values[i] = (i % 3 == 0) ? 0.0f : static_cast<float>(i + 1);
      StoreValue(dtype, input->MutableData(), i, values[i]);
    }
    std::memset(output->MutableData(), 0, static_cast<size_t>(kOutRows * kRank) * sizeof(int32_t));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_NonZero};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *out_data = reinterpret_cast<const int32_t *>(output->data());
    int row = 0;
    for (int i = 0; i < kLength; ++i) {
      if (values[i] == 0.0f) {
        continue;
      }
      int index = i;
      for (int j = 0; j < kRank; ++j) {
        EXPECT_EQ(out_data[row * kRank + j], index / kStrides[j]) << "row=" << row << " dim=" << j;
        index %= kStrides[j];
      }
      ++row;
    }

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunNullDataRejected() {
    InitDSPRuntime();
    auto *input = new lite::Tensor(kNumberTypeFloat32, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeInt32, {kOutRows, kRank}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(output->data(), nullptr);
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_NonZero};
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

TEST_F(TestDSP_NonZero, NonZero_Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_NonZero, NonZero_Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_NonZero, NonZero_Int32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_NonZero, NonZero_Int16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_NonZero, NonZero_C64) { RunCase(kNumberTypeComplex64); }
TEST_F(TestDSP_NonZero, NonZero_NullDataRejected) { RunNullDataRejected(); }

namespace {
Tensor *Issue43807MakeTensor(TypeId dtype, const std::vector<int> &shape) {
  return new Tensor(dtype, shape, NHWC, lite::Category::VAR);
}

template <class T>
T *Issue43807MakeParam(schema::PrimitiveType type) {
  auto *param = reinterpret_cast<T *>(calloc(1, sizeof(T)));
  if (param != nullptr) {
    param->op_parameter_.type_ = type;
  }
  return param;
}

OpParameter *Issue43807MakeBaseParam(schema::PrimitiveType type) {
  auto *param = reinterpret_cast<OpParameter *>(calloc(1, sizeof(OpParameter)));
  if (param != nullptr) {
    param->type_ = type;
  }
  return param;
}
}  // namespace

TEST_F(TestDSP_NonZero, ZJ7593_NonZeroRejectsInsufficientOutputRows) {
  InitDSPRuntime();
  auto *input = Issue43807MakeTensor(kNumberTypeFloat32, {2, 2, 2});
  auto *output = Issue43807MakeTensor(kNumberTypeInt32, {7, 3});
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_NonZero};
  auto *kernel = KernelRegistry::GetInstance()->GetCreator(key)(
    {input}, {output}, Issue43807MakeBaseParam(schema::PrimitiveType_NonZero), ctx, key);
  EXPECT_EQ(kernel, nullptr);
  delete input;
  delete output;
  delete ctx;
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
