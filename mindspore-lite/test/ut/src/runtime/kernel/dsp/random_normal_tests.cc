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
// Sample count large enough for the Gaussian mean/scale statistics to converge.
constexpr int kSampleCount = 50000;
// Non-default parameters so the tests fail if mean/scale are not passed through to the SDK.
constexpr float kMean = 2.0f;
constexpr float kScale = 3.0f;
constexpr float kSeed = 1234.0f;
constexpr int kShapeDims = 1;
constexpr float kMeanSigmaFactor = 3.0f;
constexpr float kScaleRelTolFp32 = 0.10f;
constexpr float kScaleRelTolFp16 = 0.15f;
constexpr int kWrongInputDtype = kNumberTypeInt32;

OpParameter *CreateRandomNormalParam() {
  auto *param = reinterpret_cast<RandomNormalParam *>(malloc(sizeof(RandomNormalParam)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(RandomNormalParam));
  param->op_parameter_.type_ = schema::PrimitiveType_RandomNormal;
  param->seed_ = kSeed;
  param->mean_ = kMean;
  param->scale_ = kScale;
  return reinterpret_cast<OpParameter *>(param);
}

struct Stats {
  double mean;
  double scale;
};

bool ComputeStats(const std::vector<float> &values, Stats *stats) {
  if (values.size() < 2) {
    return false;
  }
  const double sum = std::accumulate(values.begin(), values.end(), 0.0);
  const double mean = sum / static_cast<double>(values.size());
  double variance = 0.0;
  for (float v : values) {
    const double diff = static_cast<double>(v) - mean;
    variance += diff * diff;
  }
  stats->mean = mean;
  stats->scale = std::sqrt(variance / static_cast<double>(values.size() - 1));
  return true;
}

bool CheckStats(const Stats &stats, float scale_rel_tol) {
  const double mean_tol = static_cast<double>(kMeanSigmaFactor * kScale) / std::sqrt(static_cast<double>(kSampleCount));
  const double scale_tol = static_cast<double>(scale_rel_tol * kScale);
  return std::fabs(stats.mean - kMean) <= mean_tol && std::fabs(stats.scale - kScale) <= scale_tol;
}

std::vector<float> ReadOutput(TypeId dtype, void *data) {
  std::vector<float> values(kSampleCount);
  if (dtype == kNumberTypeFloat16) {
    auto *fp16 = reinterpret_cast<uint16_t *>(data);
    for (int i = 0; i < kSampleCount; ++i) {
      values[i] = Fp16ToFp32(fp16[i]);
    }
  } else {
    auto *fp32 = reinterpret_cast<const float *>(data);
    for (int i = 0; i < kSampleCount; ++i) {
      values[i] = fp32[i];
    }
  }
  return values;
}
}  // namespace

class TestDSP_RandomNormal : public DSPCommonTest {
 public:
  void RunRandomNormalCase(TypeId dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = CreateRandomNormalParam();
    ASSERT_NE(param, nullptr);

    // RandomNormalInferShape copies the shape input dtype and format to output.
    auto *shape_tensor = new lite::Tensor(dtype, {kShapeDims}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    ASSERT_NE(shape_tensor->MutableData(), nullptr);
    std::memset(shape_tensor->MutableData(), 0, static_cast<size_t>(kShapeDims) * lite::DataTypeSize(dtype));
    inputs.push_back(shape_tensor);

    auto *output = new lite::Tensor(dtype, {kSampleCount}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, static_cast<size_t>(kSampleCount) * lite::DataTypeSize(dtype));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_RandomNormal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    std::vector<float> actual = ReadOutput(dtype, output->MutableData());
    Stats stats{0.0, 0.0};
    ASSERT_TRUE(ComputeStats(actual, &stats));
    const float scale_rel_tol = dtype == kNumberTypeFloat16 ? kScaleRelTolFp16 : kScaleRelTolFp32;
    EXPECT_TRUE(CheckStats(stats, scale_rel_tol))
      << "dtype=" << static_cast<int>(dtype) << " mean=" << stats.mean << " scale=" << stats.scale;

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

  void ExpectRejected(TypeId shape_dtype, TypeId out_dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = CreateRandomNormalParam();
    ASSERT_NE(param, nullptr);

    auto *shape_tensor = new lite::Tensor(shape_dtype, {kShapeDims}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(out_dtype, {kSampleCount}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    inputs.push_back(shape_tensor);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, out_dtype, NHWC, schema::PrimitiveType_RandomNormal};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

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

TEST_F(TestDSP_RandomNormal, RandomNormal_Fp32) { RunRandomNormalCase(kNumberTypeFloat32); }
TEST_F(TestDSP_RandomNormal, RandomNormal_Fp16) { RunRandomNormalCase(kNumberTypeFloat16); }

TEST_F(TestDSP_RandomNormal, RandomNormal_ShapeDtypeMismatch_FallsBackToCpu) {
  ExpectRejected(static_cast<TypeId>(kWrongInputDtype), kNumberTypeFloat32);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
