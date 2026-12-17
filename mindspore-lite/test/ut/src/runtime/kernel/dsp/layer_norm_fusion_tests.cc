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
#include "nnacl_c/layer_norm_parameter.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr float kEpsilon = 1e-5f;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr int kInvalidAxis = 8;

struct NormCase {
  std::vector<int> shape;
  int begin_norm_axis{1};
  int begin_params_axis{1};
};

OpParameter *CreateLayerNormParam(float epsilon, int begin_norm_axis, int begin_params_axis) {
  auto *param = static_cast<LayerNormParameter *>(malloc(sizeof(LayerNormParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(LayerNormParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_LayerNormFusion;
  param->epsilon_ = epsilon;
  param->elementwise_affine_ = true;
  param->begin_norm_axis_ = begin_norm_axis;
  param->begin_params_axis_ = begin_params_axis;
  return reinterpret_cast<OpParameter *>(param);
}

int TotalElements(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

int OuterOf(const std::vector<int> &shape, int axis) {
  const int rank = static_cast<int>(shape.size());
  const int normalized = axis < 0 ? axis + rank : axis;
  int outer = 1;
  for (int i = 0; i < normalized; ++i) {
    outer *= shape[i];
  }
  return outer;
}

int InnerOf(const std::vector<int> &shape, int axis) {
  const int rank = static_cast<int>(shape.size());
  const int normalized = axis < 0 ? axis + rank : axis;
  int inner = 1;
  for (int i = normalized; i < rank; ++i) {
    inner *= shape[i];
  }
  return inner;
}

std::vector<float> MakeValues(size_t count, int modulus, int center, float scale) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = (static_cast<float>(static_cast<int>(i % modulus)) - static_cast<float>(center)) * scale;
  }
  return values;
}

// Reference: normalize each row over the trailing axes, then scale/shift with gamma/beta.
void ComputeReference(const std::vector<float> &input, int outer, int inner, const std::vector<float> &gamma,
                      const std::vector<float> &beta, float epsilon, std::vector<float> *output) {
  output->assign(input.size(), 0.0f);
  for (int row = 0; row < outer; ++row) {
    const float *src = input.data() + static_cast<size_t>(row) * inner;
    float *dst = output->data() + static_cast<size_t>(row) * inner;
    float sum = 0.0f;
    for (int i = 0; i < inner; ++i) {
      sum += src[i];
    }
    const float mean = sum / static_cast<float>(inner);
    float var_sum = 0.0f;
    for (int i = 0; i < inner; ++i) {
      const float d = src[i] - mean;
      var_sum += d * d;
    }
    const float std = std::sqrt(var_sum / static_cast<float>(inner) + epsilon);
    for (int i = 0; i < inner; ++i) {
      dst[i] = (src[i] - mean) / std * gamma[static_cast<size_t>(i)] + beta[static_cast<size_t>(i)];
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

void StoreFloats(TypeId dtype, void *data, const std::vector<float> &values, size_t offset = 0) {
  if (dtype == kNumberTypeFloat16) {
    auto *out = reinterpret_cast<uint16_t *>(data);
    for (size_t i = 0; i < values.size(); ++i) {
      out[offset + i] = Fp32ToFp16(values[i]);
    }
    return;
  }
  auto *out = reinterpret_cast<float *>(data);
  for (size_t i = 0; i < values.size(); ++i) {
    out[offset + i] = values[i];
  }
}

float LoadFloat(TypeId dtype, const void *data, size_t index) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
  }
  return reinterpret_cast<const float *>(data)[index];
}

void CheckOutput(TypeId dtype, const void *data, const std::vector<float> &expected) {
  const float err = dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(LoadFloat(dtype, data, i), expected[i], err) << "output[" << i << "]";
  }
}

kernel::KernelKey LookupKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_LayerNormFusion};
}
}  // namespace

class TestDSP_LayerNormFusion : public DSPCommonTest {
 public:
  void RunCase(const NormCase &tc, TypeId dtype) {
    InitDSPRuntime();
    const int outer = OuterOf(tc.shape, tc.begin_norm_axis);
    const int inner = InnerOf(tc.shape, tc.begin_norm_axis);
    const int param_inner = InnerOf(tc.shape, tc.begin_params_axis);
    const size_t total = static_cast<size_t>(TotalElements(tc.shape));

    auto *param = CreateLayerNormParam(kEpsilon, tc.begin_norm_axis, tc.begin_params_axis);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(dtype, tc.shape, allocator_);
    auto *gamma = CreateDspTensor(dtype, {param_inner}, allocator_);
    auto *beta = CreateDspTensor(dtype, {param_inner}, allocator_);
    auto *output = CreateDspTensor(dtype, tc.shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(gamma, nullptr);
    ASSERT_NE(beta, nullptr);
    ASSERT_NE(output, nullptr);
    std::memset(output->MutableData(), 0, output->Size());

    const std::vector<float> in_f = MakeValues(total, 17, 8, 0.25f);
    const std::vector<float> gamma_f = MakeValues(static_cast<size_t>(param_inner), 7, 3, 0.1f);
    const std::vector<float> beta_f = MakeValues(static_cast<size_t>(param_inner), 5, 2, 0.05f);
    StoreFloats(dtype, input->MutableData(), in_f);
    StoreFloats(dtype, gamma->MutableData(), gamma_f);
    StoreFloats(dtype, beta->MutableData(), beta_f);

    std::vector<lite::Tensor *> inputs = {input, gamma, beta};
    std::vector<lite::Tensor *> outputs = {output};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LookupKernelKey(dtype));
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LookupKernelKey(dtype));
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    std::vector<float> expected;
    ComputeReference(in_f, outer, inner, gamma_f, beta_f, kEpsilon, &expected);
    CheckOutput(dtype, output->data(), expected);

    delete kernel;
    delete input;
    delete gamma;
    delete beta;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectCreateRejected(const NormCase &tc, TypeId gamma_dtype, int gamma_len) {
    InitDSPRuntime();
    auto *param = CreateLayerNormParam(kEpsilon, tc.begin_norm_axis, tc.begin_params_axis);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(kNumberTypeFloat32, tc.shape, allocator_);
    auto *gamma = CreateDspTensor(gamma_dtype, {gamma_len}, allocator_);
    auto *beta = CreateDspTensor(kNumberTypeFloat32, {gamma_len}, allocator_);
    auto *output = CreateDspTensor(kNumberTypeFloat32, tc.shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(gamma, nullptr);
    ASSERT_NE(beta, nullptr);
    ASSERT_NE(output, nullptr);

    std::vector<lite::Tensor *> inputs = {input, gamma, beta};
    std::vector<lite::Tensor *> outputs = {output};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LookupKernelKey(kNumberTypeFloat32));
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LookupKernelKey(kNumberTypeFloat32));
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete input;
    delete gamma;
    delete beta;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_LayerNormFusion, Fp32_2D_Axis1) {
  NormCase tc;
  tc.shape = {4, 16};
  tc.begin_norm_axis = 1;
  tc.begin_params_axis = 1;
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LayerNormFusion, Fp16_2D_Axis1) {
  NormCase tc;
  tc.shape = {4, 32};
  tc.begin_norm_axis = 1;
  tc.begin_params_axis = 1;
  RunCase(tc, kNumberTypeFloat16);
}

TEST_F(TestDSP_LayerNormFusion, Fp32_3D_NegativeAxis) {
  NormCase tc;
  tc.shape = {2, 3, 16};
  tc.begin_norm_axis = -1;
  tc.begin_params_axis = -1;
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LayerNormFusion, Fp32_NormWholeTensor) {
  NormCase tc;
  tc.shape = {3, 32};
  tc.begin_norm_axis = 0;
  tc.begin_params_axis = 0;
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_LayerNormFusion, InvalidAxisRejected) {
  NormCase tc;
  tc.shape = {4, 8};
  tc.begin_norm_axis = kInvalidAxis;
  tc.begin_params_axis = 1;
  ExpectCreateRejected(tc, kNumberTypeFloat32, 8);
}

TEST_F(TestDSP_LayerNormFusion, DtypeMismatchRejected) {
  NormCase tc;
  tc.shape = {4, 8};
  tc.begin_norm_axis = 1;
  tc.begin_params_axis = 1;
  ExpectCreateRejected(tc, kNumberTypeFloat16, 8);
}

TEST_F(TestDSP_LayerNormFusion, GammaSizeMismatchRejected) {
  NormCase tc;
  tc.shape = {4, 8};
  tc.begin_norm_axis = 1;
  tc.begin_params_axis = 1;
  ExpectCreateRejected(tc, kNumberTypeFloat32, 4);
}

TEST_F(TestDSP_LayerNormFusion, AxesDifferRejected) {
  NormCase tc;
  tc.shape = {2, 3, 4};
  tc.begin_norm_axis = 2;
  tc.begin_params_axis = 1;
  ExpectCreateRejected(tc, kNumberTypeFloat32, 12);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
