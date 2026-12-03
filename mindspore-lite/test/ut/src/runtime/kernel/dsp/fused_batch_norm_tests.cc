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

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/batchnorm_parameter.h"
#include "src/litert/kernel/dsp/kernel/fused_batch_norm.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The layer every case normalizes: four units of eight channels, the channel
// axis last, which is the one the device indexes the vectors by.
constexpr int64_t kUnits = 4;
constexpr int64_t kChannels = 8;
constexpr int64_t kLength = kUnits * kChannels;
// The activations walk this interval, so both sides of a channel mean are met.
constexpr int kValueCycle = 21;
constexpr int kValueMiddle = 10;
constexpr float kValueStep = 0.25f;
constexpr int kValueStride = 5;
// Each vector a channel is read against: what it is moved by, what it is divided
// by, where it is centred, and how wide it is. All of them change along with the
// channel, so a layer that mixed two channels up cannot come out right.
constexpr float kScaleBase = 1.0f;
constexpr float kScaleStep = 0.125f;
constexpr float kOffsetBase = -1.0f;
constexpr float kOffsetStep = 0.25f;
constexpr float kMeanBase = -2.0f;
constexpr float kMeanStep = 0.5f;
constexpr float kVarianceBase = 1.0f;
constexpr float kVarianceStep = 0.5f;
// The number the variance is steadied by, and the one the layer would have moved
// with had it been training.
constexpr float kEpsilon = 1e-3f;
constexpr float kMomentum = 0.9f;
constexpr float kNegativeEpsilon = -1e-3f;
// The bounds the neighbouring inference kernel is held to: exact for the full
// width, and a hundredth for a half, which is what the square root costs.
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;
// The five operands the operator is named by, and the four of them that are
// vectors rather than the activations.
constexpr size_t kAllInputs = kernel::INPUT_TENSOR_SIZE_5;
constexpr size_t kMissingOperand = kernel::INPUT_TENSOR_SIZE_4;
constexpr int kStatisticCount = 4;

float ChannelValue(int64_t channel, float base, float step) { return base + step * static_cast<float>(channel); }

float ActivationValue(int64_t index) {
  return static_cast<float>((index * kValueStride) % kValueCycle - kValueMiddle) * kValueStep;
}
}  // namespace

class TestDSP_FusedBatchNorm : public DSPCommonTest {
 public:
  // One layer. The four vectors are held in the width the activations are, each
  // of them as long as there are channels, and the result is read against the
  // element centred, divided, scaled and moved by its own channel.
  void RunNorm(TypeId dtype, const std::vector<int> &in_shape, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<BatchNormParameter *>(malloc(sizeof(BatchNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(BatchNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_FusedBatchNorm;
    param->epsilon_ = kEpsilon;
    param->momentum_ = kMomentum;
    param->is_training_ = 0;

    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < kLength; ++i) {
      StoreValue(input, i, dtype, ActivationValue(i));
    }
    inputs.push_back(input);

    const std::vector<float> bases = {kScaleBase, kOffsetBase, kMeanBase, kVarianceBase};
    const std::vector<float> steps = {kScaleStep, kOffsetStep, kMeanStep, kVarianceStep};
    for (int statistic = 0; statistic < kStatisticCount; ++statistic) {
      auto *tensor = new lite::Tensor(dtype, {static_cast<int>(kChannels)}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, tensor->MallocData(allocator_));
      for (int64_t channel = 0; channel < kChannels; ++channel) {
        StoreValue(tensor, channel, dtype,
                   ChannelValue(channel, bases[static_cast<size_t>(statistic)], steps[static_cast<size_t>(statistic)]));
      }
      inputs.push_back(tensor);
    }

    auto *output = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FusedBatchNorm};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t i = 0; i < kLength; ++i) {
      const int64_t channel = i % kChannels;
      const float shifted = LoadValue(input, i, dtype) - LoadValue(inputs[3], channel, dtype);
      const float spread = std::sqrt(LoadValue(inputs[4], channel, dtype) + kEpsilon);
      const float expected =
        shifted / spread * LoadValue(inputs[1], channel, dtype) + LoadValue(inputs[2], channel, dtype);
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "fused_batch_norm differs at element " << i;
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

  // A key the registry holds nothing for: the operator is left to the CPU rather
  // than run wrong on the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FusedBatchNorm};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the activation shapes a case names, the
  // vectors in a width of their own and as long as a case says. Nothing is
  // filled, because the kernel has to refuse the layer before it reads anything.
  void ExpectRejected(TypeId dtype, const std::vector<int> &in_shape, const std::vector<int> &out_shape,
                      TypeId stat_dtype, int64_t stat_length) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<BatchNormParameter *>(malloc(sizeof(BatchNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(BatchNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_FusedBatchNorm;
    param->epsilon_ = kEpsilon;

    inputs.push_back(new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR));
    for (int statistic = 0; statistic < kStatisticCount; ++statistic) {
      inputs.push_back(
        new lite::Tensor(stat_dtype, {static_cast<int>(stat_length)}, NHWC, lite::Category::CONST_TENSOR));
    }
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));
    ExpectNoKernelBuiltFrom(inputs, outputs, reinterpret_cast<OpParameter *>(param), dtype);
    UninitDSPRuntime();
  }

  // A layer whose operands stop short of the four vectors, or whose parameter
  // asks for more than the device keeps: a training node, or an epsilon the
  // square root cannot be taken of.
  void ExpectRefusedByParameter(TypeId dtype, bool is_training, float epsilon, size_t input_count) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<BatchNormParameter *>(malloc(sizeof(BatchNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(BatchNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_FusedBatchNorm;
    param->epsilon_ = epsilon;
    param->is_training_ = is_training ? 1 : 0;

    const std::vector<int> shape = {static_cast<int>(kUnits), static_cast<int>(kChannels)};
    inputs.push_back(new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR));
    for (size_t statistic = 1; statistic < input_count; ++statistic) {
      inputs.push_back(new lite::Tensor(dtype, {static_cast<int>(kChannels)}, NHWC, lite::Category::CONST_TENSOR));
    }
    outputs.push_back(new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR));
    ExpectNoKernelBuiltFrom(inputs, outputs, reinterpret_cast<OpParameter *>(param), dtype);
    UninitDSPRuntime();
  }

 private:
  // The two ends of a refusal: the registry is asked for the operator, and what
  // it hands back has to be nothing.
  void ExpectNoKernelBuiltFrom(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                               OpParameter *param, TypeId dtype) {
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FusedBatchNorm};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
  }

  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    if (dtype == kNumberTypeFloat32) {
      return reinterpret_cast<const float *>(tensor->data())[index];
    }
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    }
    reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
  }
};

TEST_F(TestDSP_FusedBatchNorm, Fp32) {
  RunNorm(kNumberTypeFloat32, {static_cast<int>(kUnits), static_cast<int>(kChannels)}, kFp32ErrBound);
}
// The same layer with the units spread over the axes a picture has, the channels
// still last.
TEST_F(TestDSP_FusedBatchNorm, Fp32Image) {
  RunNorm(kNumberTypeFloat32, {1, 2, 2, static_cast<int>(kChannels)}, kFp32ErrBound);
}
TEST_F(TestDSP_FusedBatchNorm, Fp16) {
  RunNorm(kNumberTypeFloat16, {static_cast<int>(kUnits), static_cast<int>(kChannels)}, kFp16ErrBound);
}

TEST_F(TestDSP_FusedBatchNorm, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_FusedBatchNorm, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
// The vectors are read in the width the activations are in, which is not a width
// this kernel can mix.
TEST_F(TestDSP_FusedBatchNorm, StatisticWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat16, {static_cast<int>(kUnits), static_cast<int>(kChannels)},
                 {static_cast<int>(kUnits), static_cast<int>(kChannels)}, kNumberTypeFloat32, kChannels);
}
// A vector that does not hold one value for every channel.
TEST_F(TestDSP_FusedBatchNorm, StatisticLengthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {static_cast<int>(kUnits), static_cast<int>(kChannels)},
                 {static_cast<int>(kUnits), static_cast<int>(kChannels)}, kNumberTypeFloat32, kChannels / 2);
}
// An output that is not the activation it came from.
TEST_F(TestDSP_FusedBatchNorm, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {static_cast<int>(kUnits), static_cast<int>(kChannels)},
                 {static_cast<int>(kUnits), static_cast<int>(kChannels / 2)}, kNumberTypeFloat32, kChannels);
}
// A channel axis of nothing at all.
TEST_F(TestDSP_FusedBatchNorm, EmptyChannelIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {static_cast<int>(kUnits), 0}, {static_cast<int>(kUnits), 0}, kNumberTypeFloat32,
                 kChannels);
}
TEST_F(TestDSP_FusedBatchNorm, TrainingIsRejected) {
  ExpectRefusedByParameter(kNumberTypeFloat32, true, kEpsilon, kAllInputs);
}
TEST_F(TestDSP_FusedBatchNorm, NegativeEpsilonIsRejected) {
  ExpectRefusedByParameter(kNumberTypeFloat32, false, kNegativeEpsilon, kAllInputs);
}
TEST_F(TestDSP_FusedBatchNorm, MissingOperandIsRejected) {
  ExpectRefusedByParameter(kNumberTypeFloat32, false, kEpsilon, kMissingOperand);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
