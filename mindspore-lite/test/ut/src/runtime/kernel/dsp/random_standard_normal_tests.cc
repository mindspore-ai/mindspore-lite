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
#include <numeric>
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
constexpr int kSampleCount = 50000;
constexpr float kSeed = 1234.0f;
constexpr int kShapeDims = 1;
constexpr float kMeanSigmaFactor = 4.0f;
constexpr float kScaleRelTolFp32 = 0.10f;
constexpr float kScaleRelTolFp16 = 0.15f;

OpParameter *CreateParam(float seed) {
  auto *param = reinterpret_cast<RandomNormalParam *>(malloc(sizeof(RandomNormalParam)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(RandomNormalParam));
  param->op_parameter_.type_ = schema::PrimitiveType_RandomStandardNormal;
  param->seed_ = seed;
  return reinterpret_cast<OpParameter *>(param);
}

std::vector<float> ReadOutput(TypeId dtype, const void *data) {
  std::vector<float> values(kSampleCount);
  if (dtype == kNumberTypeFloat16) {
    const auto *fp16 = reinterpret_cast<const uint16_t *>(data);
    for (int i = 0; i < kSampleCount; ++i) {
      values[i] = Fp16ToFp32(fp16[i]);
    }
  } else {
    const auto *fp32 = reinterpret_cast<const float *>(data);
    for (int i = 0; i < kSampleCount; ++i) {
      values[i] = fp32[i];
    }
  }
  return values;
}
}  // namespace

class TestDSP_RandomStandardNormal : public DSPCommonTest {
 public:
  void RunDistributionCase(TypeId dtype) {
    InitDSPRuntime();
    auto *shape_tensor =
      new lite::Tensor(kNumberTypeInt32, {kShapeDims}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, {kSampleCount}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = kSampleCount;
    std::memset(output->MutableData(), 0, static_cast<size_t>(kSampleCount) * lite::DataTypeSize(dtype));

    auto *param = CreateParam(kSeed);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC,
                             schema::PrimitiveType_RandomStandardNormal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape_tensor}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const std::vector<float> values = ReadOutput(dtype, output->data());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    const double mean = sum / static_cast<double>(values.size());
    double variance = 0.0;
    for (float v : values) {
      const double diff = static_cast<double>(v) - mean;
      variance += diff * diff;
    }
    const double scale = std::sqrt(variance / static_cast<double>(values.size() - 1));
    const double mean_tol = static_cast<double>(kMeanSigmaFactor) / std::sqrt(static_cast<double>(kSampleCount));
    const double scale_tol = dtype == kNumberTypeFloat16 ? kScaleRelTolFp16 : kScaleRelTolFp32;
    EXPECT_LE(std::fabs(mean), mean_tol) << "dtype=" << static_cast<int>(dtype) << " mean=" << mean;
    EXPECT_LE(std::fabs(scale - 1.0), scale_tol) << "dtype=" << static_cast<int>(dtype) << " scale=" << scale;

    delete kernel;
    delete shape_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunDeterminismCase() {
    InitDSPRuntime();
    auto *shape_tensor =
      new lite::Tensor(kNumberTypeInt32, {kShapeDims}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = kSampleCount;
    auto *out1 = new lite::Tensor(kNumberTypeFloat32, {kSampleCount}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *out2 = new lite::Tensor(kNumberTypeFloat32, {kSampleCount}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, out1->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, out2->MallocData(allocator_));
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC,
                             schema::PrimitiveType_RandomStandardNormal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel1 = creator({shape_tensor}, {out1}, CreateParam(kSeed), ctx, key);
    auto *kernel2 = creator({shape_tensor}, {out2}, CreateParam(kSeed), ctx, key);
    ASSERT_NE(kernel1, nullptr);
    ASSERT_NE(kernel2, nullptr);
    ASSERT_EQ(kernel1->Run(), lite::RET_OK);
    ASSERT_EQ(kernel2->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(out1->data(), out2->data(), static_cast<size_t>(kSampleCount) * sizeof(float)));

    delete kernel1;
    delete kernel2;
    delete shape_tensor;
    delete out1;
    delete out2;
    delete ctx;
    UninitDSPRuntime();
  }

  void RunWrongShapeDtypeRejected() {
    InitDSPRuntime();
    auto *shape_tensor =
      new lite::Tensor(kNumberTypeFloat32, {kShapeDims}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, {kSampleCount}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    // The kernel is registered by input dtype (int32); fetch the creator with that key, then pass a
    // wrong-dtype shape tensor so that CheckSpecs - not the registry - rejects it.
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC,
                             schema::PrimitiveType_RandomStandardNormal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape_tensor}, {output}, CreateParam(kSeed), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete shape_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_RandomStandardNormal, RandomStandardNormal_Fp32) { RunDistributionCase(kNumberTypeFloat32); }
TEST_F(TestDSP_RandomStandardNormal, RandomStandardNormal_Fp16) { RunDistributionCase(kNumberTypeFloat16); }
TEST_F(TestDSP_RandomStandardNormal, RandomStandardNormal_Determinism) { RunDeterminismCase(); }
TEST_F(TestDSP_RandomStandardNormal, RandomStandardNormal_WrongShapeDtypeRejected) { RunWrongShapeDtypeRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
