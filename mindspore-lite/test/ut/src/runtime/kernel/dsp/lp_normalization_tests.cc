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

#ifdef SUPPORT_FT04

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <numeric>
#include <string>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "src/litert/kernel/dsp/kernel/lp_normalization.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr float kEpsilon = 1e-5f;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;

struct LpCase {
  std::vector<int> shape;
  int axis{-1};
  int p{2};
};

OpParameter *CreateLpNormalizationParam(int axis, int p) {
  auto *param = static_cast<kernel::LpNormalizationParameter *>(malloc(sizeof(kernel::LpNormalizationParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(kernel::LpNormalizationParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_LpNormalization;
  param->axis_ = axis;
  param->p_ = p;
  return reinterpret_cast<OpParameter *>(param);
}

int TotalElements(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

int PositiveAxis(int axis, int rank) { return axis < 0 ? axis + rank : axis; }

std::vector<float> MakeValues(size_t count, int modulus, int center, float scale) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = (static_cast<float>(static_cast<int>(i % modulus)) - static_cast<float>(center)) * scale;
  }
  return values;
}

// Reference: each contiguous row along the last axis is scaled by the inverse of its Lp norm.
void ComputeRowReference(const std::vector<float> &input, int rows, int inner, int p, std::vector<float> *output) {
  output->assign(input.size(), 0.0f);
  const float inv_p = 1.0f / static_cast<float>(p);
  for (int r = 0; r < rows; ++r) {
    const float *src = input.data() + static_cast<size_t>(r) * inner;
    float *dst = output->data() + static_cast<size_t>(r) * inner;
    float sum = 0.0f;
    for (int i = 0; i < inner; ++i) {
      sum += std::pow(std::fabs(src[i]), static_cast<float>(p));
    }
    const float norm = std::pow(sum + kEpsilon, inv_p);
    for (int i = 0; i < inner; ++i) {
      dst[i] = src[i] / norm;
    }
  }
}

lite::Tensor *CreateDspTensor(TypeId dtype, const std::vector<int> &shape,
                              const std::shared_ptr<lite::dsp::DSPAllocator> &allocator) {
  auto *tensor = new (std::nothrow) lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  tensor->set_allocator(allocator);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

void StoreFloats(TypeId dtype, void *data, const std::vector<float> &values) {
  if (dtype == kNumberTypeFloat16) {
    auto *out = reinterpret_cast<uint16_t *>(data);
    for (size_t i = 0; i < values.size(); ++i) {
      out[i] = Fp32ToFp16(values[i]);
    }
    return;
  }
  auto *out = reinterpret_cast<float *>(data);
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = values[i];
  }
}

void CheckOutput(TypeId dtype, const void *data, const std::vector<float> &expected) {
  const float err = dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float actual = dtype == kNumberTypeFloat16 ? Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[i])
                                                     : reinterpret_cast<const float *>(data)[i];
    EXPECT_NEAR(actual, expected[i], err) << "output[" << i << "]";
  }
}

kernel::KernelKey LpKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LpNormalization};
}
}  // namespace

class TestDSP_LpNormalization : public DSPCommonTest {
 public:
  void RunCase(const LpCase &tc, TypeId dtype) {
    InitDSPRuntime();
    const int rank = static_cast<int>(tc.shape.size());
    const int axis = PositiveAxis(tc.axis, rank);
    const int inner = tc.shape[axis];
    const int rows = TotalElements(tc.shape) / inner;
    const size_t total = static_cast<size_t>(TotalElements(tc.shape));

    auto *param = CreateLpNormalizationParam(tc.axis, tc.p);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(dtype, tc.shape, allocator_);
    auto *output = CreateDspTensor(dtype, tc.shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    std::memset(output->MutableData(), 0, output->Size());

    const std::vector<float> in_f = MakeValues(total, 17, 8, 0.25f);
    StoreFloats(dtype, input->MutableData(), in_f);

    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LpKernelKey(dtype));
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LpKernelKey(dtype));
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    std::vector<float> expected;
    ComputeRowReference(in_f, rows, inner, tc.p, &expected);
    CheckOutput(dtype, output->data(), expected);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  // A contract the scheduler must reject when the kernel is created.
  void ExpectCreateRejected(const LpCase &tc, TypeId input_dtype) {
    InitDSPRuntime();
    auto *param = CreateLpNormalizationParam(tc.axis, tc.p);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(input_dtype, tc.shape, allocator_);
    auto *output = CreateDspTensor(kNumberTypeFloat32, tc.shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);

    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LpKernelKey(kNumberTypeFloat32));
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LpKernelKey(kNumberTypeFloat32));
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_LpNormalization, Fp32_L2_AxisLast) {
  LpCase tc;
  tc.shape = {4, 16};
  tc.axis = -1;
  tc.p = 2;
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LpNormalization, Fp16_L2_AxisLast) {
  LpCase tc;
  tc.shape = {4, 16};
  tc.axis = -1;
  tc.p = 2;
  RunCase(tc, kNumberTypeFloat16);
}

TEST_F(TestDSP_LpNormalization, Fp32_L1_AxisLast) {
  LpCase tc;
  tc.shape = {4, 16};
  tc.axis = -1;
  tc.p = 1;
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LpNormalization, Fp32_L3_AxisLast) {
  LpCase tc;
  tc.shape = {2, 3, 8};
  tc.axis = 2;
  tc.p = 3;
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LpNormalization, InvalidAxisRejected) {
  LpCase tc;
  tc.shape = {4, 16};
  tc.axis = 8;
  tc.p = 2;
  ExpectCreateRejected(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LpNormalization, NonLastAxisRejected) {
  LpCase tc;
  tc.shape = {2, 4, 8};
  tc.axis = 1;
  tc.p = 2;
  ExpectCreateRejected(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LpNormalization, InvalidPRejected) {
  LpCase tc;
  tc.shape = {4, 16};
  tc.axis = -1;
  tc.p = 0;
  ExpectCreateRejected(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LpNormalization, DtypeMismatchRejected) {
  LpCase tc;
  tc.shape = {4, 16};
  tc.axis = -1;
  tc.p = 2;
  ExpectCreateRejected(tc, kNumberTypeFloat16);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
