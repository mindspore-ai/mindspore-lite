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
#include <functional>
#include <numeric>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/cumsum_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
const std::vector<int> kShape = {2, 4, 3};
constexpr int kAxis = 1;
constexpr int kNegAxis = -2;
constexpr float kTolFp32 = 1e-3f;
constexpr float kTolFp16 = 0.5f;

OpParameter *CreateParam(bool exclusive, bool reverse) {
  auto *param = reinterpret_cast<CumSumParameter *>(malloc(sizeof(CumSumParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(CumSumParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_CumSum;
  param->exclusive_ = exclusive;
  param->reverse_ = reverse;
  return reinterpret_cast<OpParameter *>(param);
}

int TotalElems(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

struct Elem {
  double re;
  double im;
};

Elem GenElem(int seed, bool complex) {
  const double re = static_cast<double>((seed % 7) - 3);
  return {re, complex ? -re * 0.5 : 0.0};
}

void StoreElem(void *data, TypeId dtype, int index, const Elem &v) {
  switch (dtype) {
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(data)[index] = static_cast<float>(v.re);
      break;
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(data)[index] = Fp32ToFp16(static_cast<float>(v.re));
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(data)[index] = static_cast<int16_t>(v.re);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(data)[index] = static_cast<int32_t>(v.re);
      break;
    case kNumberTypeComplex64:
      reinterpret_cast<float *>(data)[index * 2] = static_cast<float>(v.re);
      reinterpret_cast<float *>(data)[index * 2 + 1] = static_cast<float>(v.im);
      break;
    default:
      break;
  }
}

Elem LoadElem(const void *data, TypeId dtype, int index) {
  switch (dtype) {
    case kNumberTypeFloat32:
      return {reinterpret_cast<const float *>(data)[index], 0.0};
    case kNumberTypeFloat16:
      return {Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]), 0.0};
    case kNumberTypeInt16:
      return {static_cast<double>(reinterpret_cast<const int16_t *>(data)[index]), 0.0};
    case kNumberTypeInt32:
      return {static_cast<double>(reinterpret_cast<const int32_t *>(data)[index]), 0.0};
    case kNumberTypeComplex64:
      return {reinterpret_cast<const float *>(data)[index * 2], reinterpret_cast<const float *>(data)[index * 2 + 1]};
    default:
      return {0.0, 0.0};
  }
}

void FillInput(void *data, TypeId dtype, int count) {
  const bool complex = dtype == kNumberTypeComplex64;
  for (int i = 0; i < count; ++i) {
    StoreElem(data, dtype, i, GenElem(i + 1, complex));
  }
}

std::vector<Elem> ComputeReference(const std::vector<Elem> &input, int out_dim, int axis_dim, int inner_dim,
                                   bool exclusive) {
  std::vector<Elem> output(input.size());
  for (int o = 0; o < out_dim; ++o) {
    for (int k = 0; k < inner_dim; ++k) {
      Elem acc{0.0, 0.0};
      for (int j = 0; j < axis_dim; ++j) {
        const size_t idx = (static_cast<size_t>(o) * axis_dim + j) * inner_dim + k;
        output[idx] = exclusive ? acc : Elem{acc.re + input[idx].re, acc.im + input[idx].im};
        acc.re += input[idx].re;
        acc.im += input[idx].im;
      }
    }
  }
  return output;
}

std::vector<Elem> BuildReference(TypeId dtype, const void *input_data, int axis, bool exclusive) {
  const int count = TotalElems(kShape);
  std::vector<Elem> in_values(count);
  for (int i = 0; i < count; ++i) {
    in_values[i] = LoadElem(input_data, dtype, i);
  }
  const int axis_norm = axis >= 0 ? axis : static_cast<int>(kShape.size()) + axis;
  int out_dim = 1;
  int axis_dim = kShape[axis_norm];
  int inner_dim = 1;
  for (int i = 0; i < axis_norm; ++i) {
    out_dim *= kShape[i];
  }
  for (int i = axis_norm + 1; i < static_cast<int>(kShape.size()); ++i) {
    inner_dim *= kShape[i];
  }
  return ComputeReference(in_values, out_dim, axis_dim, inner_dim, exclusive);
}
}  // namespace

class TestDSP_CumSum : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, int axis, bool exclusive) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(exclusive, false);
    ASSERT_NE(param, nullptr);

    const int count = TotalElems(kShape);
    auto *input = new lite::Tensor(dtype, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *axis_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    FillInput(input->MutableData(), dtype, count);
    *reinterpret_cast<int *>(axis_tensor->MutableData()) = axis;
    inputs.push_back(input);
    inputs.push_back(axis_tensor);
    outputs.push_back(output);

    const std::vector<Elem> expected = BuildReference(dtype, input->MutableData(), axis, exclusive);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_CumSum};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
    for (int i = 0; i < count; ++i) {
      const Elem actual = LoadElem(output->MutableData(), dtype, i);
      Elem want = expected[i];
      if (dtype == kNumberTypeFloat16) {
        want.re = Fp16ToFp32(Fp32ToFp16(static_cast<float>(want.re)));
      }
      EXPECT_LE(std::fabs(actual.re - want.re), tol) << "i=" << i;
      if (dtype == kNumberTypeComplex64) {
        EXPECT_LE(std::fabs(actual.im - want.im), tol) << "i=" << i << " imag";
      }
    }

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // Static shape: CheckSpecs rejects at creator. Dynamic shape (-1): creator skips CheckSpecs, Run must reject.
  void ExpectRejected(bool reverse, int axis, bool dynamic_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(false, reverse);
    ASSERT_NE(param, nullptr);

    auto *input = new lite::Tensor(kNumberTypeFloat32, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *axis_tensor = new lite::Tensor(kNumberTypeInt32, {1}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, kShape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    if (dynamic_shape) {
      output->set_shape({2, -1, 3});
    }
    *reinterpret_cast<int *>(axis_tensor->MutableData()) = axis;
    inputs = {input, axis_tensor};
    outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_CumSum};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    if (dynamic_shape) {
      ASSERT_NE(kernel, nullptr);
      EXPECT_NE(kernel->Run(), lite::RET_OK);
    } else {
      EXPECT_EQ(kernel, nullptr);
    }

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_CumSum, CumSum_DynamicShapeReverseRejected) { ExpectRejected(true, kAxis, true); }
TEST_F(TestDSP_CumSum, CumSum_DynamicShapeAxisOutOfRangeRejected) {
  ExpectRejected(false, static_cast<int>(kShape.size()), true);
}
TEST_F(TestDSP_CumSum, CumSum_Fp32_Inclusive) { RunCase(kNumberTypeFloat32, kAxis, false); }
TEST_F(TestDSP_CumSum, CumSum_Fp32_Exclusive) { RunCase(kNumberTypeFloat32, kAxis, true); }
TEST_F(TestDSP_CumSum, CumSum_Fp32_NegAxis) { RunCase(kNumberTypeFloat32, kNegAxis, false); }
TEST_F(TestDSP_CumSum, CumSum_Fp16_Inclusive) { RunCase(kNumberTypeFloat16, kAxis, false); }
TEST_F(TestDSP_CumSum, CumSum_Fp16_Exclusive) { RunCase(kNumberTypeFloat16, kAxis, true); }
TEST_F(TestDSP_CumSum, CumSum_Int16) { RunCase(kNumberTypeInt16, kAxis, false); }
TEST_F(TestDSP_CumSum, CumSum_Int32) { RunCase(kNumberTypeInt32, kAxis, true); }
TEST_F(TestDSP_CumSum, CumSum_C64) { RunCase(kNumberTypeComplex64, kAxis, false); }
TEST_F(TestDSP_CumSum, CumSum_Reverse_CreatorRejected) { ExpectRejected(true, kAxis, false); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
