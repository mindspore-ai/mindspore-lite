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
#include <numeric>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

namespace mindspore::lite::dsp::test {

namespace {
// The reduction the device runs folds every axis of dy but the last one. The extents are chosen so that a
// channel collects a whole number of terms, and the values are walked along the term's position inside its
// own channel as well as along the flat index, so that the folds the channels end up with differ from one
// another: a device that trades one channel for another cannot land on the same sums.
constexpr int kBatch = 2;
constexpr int kRows = 3;
constexpr int kCols = 5;
constexpr int kChannels = 7;
// The walk the operand is filled along, and how far apart neighbouring channels start on it. Both keep the
// terms small, so a fold lands well inside what a half represents exactly.
constexpr int kValueSpan = 7;
constexpr int kChannelStep = 3;
// The bound the armc bias_add_grad test holds the device to for each width. The half bound is set by the
// accumulation rather than by overflow: folding kBatch * kRows * kCols terms into a channel that ends near
// 100 can drift by half an ulp of that magnitude per add, which is 30 * 1/32 here, while the channel sums
// are integers at least two apart.
constexpr double kFp32Bound = 1e-4;
constexpr double kFp16Bound = 1.0;
// Neither side of any expected value, so an element the device never wrote cannot pass.
constexpr double kUnwritten = -12345.5;
// The highest rank the kernel carries to the device, mirrored from the kernel file it pins.
constexpr size_t kMaxRank = 8;

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}

void StoreElement(void *buf, size_t i, TypeId t, double value) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(value));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(value);
      break;
    default:
      ADD_FAILURE() << "bias_add_grad test: unsupported dtype " << static_cast<int>(t);
      break;
  }
}

double LoadElement(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    default:
      ADD_FAILURE() << "bias_add_grad test: unsupported dtype " << static_cast<int>(t);
      return 0.0;
  }
}

double ErrorBoundOf(TypeId t) { return t == kNumberTypeFloat16 ? kFp16Bound : kFp32Bound; }

OpParameter *CreateParam() {
  auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_BiasAddGrad;
  return param;
}
}  // namespace

class TestDSP_BiasAddGrad : public DSPCommonTest {
 public:
  // One case: dy over the given shape, and the bias gradient the device folds it into.
  void RunBiasAddGradCase(TypeId dtype, const std::vector<int> &shape) {
    InitDSPRuntime();
    const int channels = shape.back();
    const size_t count = ElementsOf(shape);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *dy = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    ASSERT_NE(dy->MutableData(), nullptr);
    inputs.push_back(dy);

    auto *db = new lite::Tensor(dtype, {channels}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, db->MallocData(allocator_));
    ASSERT_NE(db->MutableData(), nullptr);
    outputs.push_back(db);

    std::vector<double> ref(static_cast<size_t>(channels), 0.0);
    for (size_t i = 0; i < count; ++i) {
      const size_t channel = i % static_cast<size_t>(channels);
      const size_t term = i / static_cast<size_t>(channels);
      const double value = static_cast<double>((channel * kChannelStep + term) % kValueSpan);
      StoreElement(dy->MutableData(), i, dtype, value);
      ref[channel] += value;
    }
    // The whole case rests on the folds differing, so a fill that quietly made them equal fails here first.
    const auto differs = std::find_if(ref.begin(), ref.end(), [&](double v) { return v != ref.front(); });
    ASSERT_NE(differs, ref.end()) << "bias_add_grad test: every channel folds to the same sum";
    // Written with something no expected value can reach, so an entry the device leaves alone fails.
    for (int c = 0; c < channels; ++c) {
      StoreElement(db->MutableData(), static_cast<size_t>(c), dtype, kUnwritten);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BiasAddGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const double bound = ErrorBoundOf(dtype);
    for (int c = 0; c < channels; ++c) {
      ASSERT_LE(std::abs(LoadElement(db->MutableData(), static_cast<size_t>(c), dtype) - ref[c]), bound)
        << "bias_add_grad channel " << c << " differs";
    }

    delete kernel;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // A width the registry holds no kernel for: the operator is left to the CPU rather than run wrong on the
  // device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BiasAddGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);
    UninitDSPRuntime();
  }

  // A contract the kernel has to turn down. The tensors are otherwise well formed, so a kernel that comes
  // back at all would run the device over a shape it reads wrongly.
  void ExpectRejected(TypeId dtype, const std::vector<int> &shape, int entries) {
    InitDSPRuntime();
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *dy = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dy->MallocData(allocator_));
    inputs.push_back(dy);
    auto *db = new lite::Tensor(dtype, {entries}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, db->MallocData(allocator_));
    outputs.push_back(db);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BiasAddGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_BiasAddGrad, Fp32) { RunBiasAddGradCase(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}); }
TEST_F(TestDSP_BiasAddGrad, Fp16) { RunBiasAddGradCase(kNumberTypeFloat16, {kBatch, kRows, kCols, kChannels}); }
// A rank of one leaves nothing to fold: the gradient is the operand itself.
TEST_F(TestDSP_BiasAddGrad, SingleAxis) { RunBiasAddGradCase(kNumberTypeFloat32, {kChannels}); }

TEST_F(TestDSP_BiasAddGrad, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_BiasAddGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
// The device folds every axis but the last one, so a gradient that is not as long as that axis would
// collect terms the shape says nothing about.
TEST_F(TestDSP_BiasAddGrad, OutputShorterThanInnermostAxisIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}, kChannels - 1);
}
TEST_F(TestDSP_BiasAddGrad, OutputLongerThanInnermostAxisIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kRows, kCols, kChannels}, kChannels + 1);
}
// The rank the kernel stops carrying at is pinned from both sides, since a fold over a dy the device cannot
// hold would collect terms from memory the graph never handed over.
TEST_F(TestDSP_BiasAddGrad, RankAtDeviceParameterLimitRuns) {
  RunBiasAddGradCase(kNumberTypeFloat32, std::vector<int>(kMaxRank, 2));
}
TEST_F(TestDSP_BiasAddGrad, RankBeyondDeviceParameterIsRejected) {
  ExpectRejected(kNumberTypeFloat32, std::vector<int>(kMaxRank + 1, 2), 2);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
