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
#include "src/litert/kernel/cpu/nnacl_c/instance_norm_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The sample every case normalizes: two samples of three channels, each channel eight units long, the channel axis
// right behind the batch one.
constexpr int kBatch = 2;
constexpr int kChannel = 3;
constexpr int kInner = 8;
// The values walk this interval, so a mean taken over the run is not the same in every channel.
constexpr int kValueCycle = 17;
constexpr int kValueMiddle = 8;
constexpr float kValueStep = 0.25f;
constexpr int kValueStride = 5;
// The scale and the shift change along with the channel, so a layer that mixed two channels up cannot come out right.
constexpr float kGammaBase = 0.5f;
constexpr float kGammaStep = 0.25f;
constexpr float kBetaBase = -1.0f;
constexpr float kBetaStep = 0.5f;
constexpr float kEpsilon = 1e-3f;
constexpr float kNegativeEpsilon = -1e-3f;
// The width of an fp32 result against the fp32 reference.
constexpr float kFp32ErrBound = 1e-4f;
constexpr size_t kStatisticCount = 2;

// What a rejection case hands the kernel. Every field starts at the description
// the operator is defined over, so a case names only the one field it breaks
// instead of filling a run of positional arguments of the same kind.
struct RejectCase {
  std::vector<int> in_shape{kBatch, kChannel, kInner};
  std::vector<int> out_shape{kBatch, kChannel, kInner};
  int64_t statistic_length{kChannel};
  TypeId statistic_dtype{kNumberTypeFloat32};
  float epsilon{kEpsilon};
};

float ActivationValue(int64_t index) {
  return static_cast<float>((index * kValueStride) % kValueCycle - kValueMiddle) * kValueStep;
}

float ChannelValue(int64_t channel, float base, float step) { return base + step * static_cast<float>(channel); }
}  // namespace

class TestDSP_InstanceNorm : public DSPCommonTest {
 public:
  // One normalization. The two vectors are held in fp32 and as long as there are channels; the result is read against
  // the mean and the variance of its own channel of its own sample.
  void RunNormCase(TypeId dtype, const std::vector<int> &in_shape, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<InstanceNormParameter *>(malloc(sizeof(InstanceNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(InstanceNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_InstanceNorm;
    param->epsilon_ = kEpsilon;

    const int64_t length = Elements(in_shape);
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < length; ++i) {
      StoreValue(input, i, dtype, ActivationValue(i));
    }
    inputs.push_back(input);

    const auto channels = static_cast<int64_t>(in_shape[1]);
    for (int64_t statistic = 0; statistic < static_cast<int64_t>(kStatisticCount); ++statistic) {
      auto *tensor =
        new lite::Tensor(kNumberTypeFloat32, {static_cast<int>(channels)}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, tensor->MallocData(allocator_));
      for (int64_t channel = 0; channel < channels; ++channel) {
        reinterpret_cast<float *>(tensor->MutableData())[channel] = (statistic == 0)
                                                                      ? ChannelValue(channel, kGammaBase, kGammaStep)
                                                                      : ChannelValue(channel, kBetaBase, kBetaStep);
      }
      inputs.push_back(tensor);
    }

    auto *output = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_InstanceNorm};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *gamma = reinterpret_cast<const float *>(inputs[1]->data());
    const auto *beta = reinterpret_cast<const float *>(inputs[2]->data());
    const int64_t inner = (in_shape.size() > 2) ? length / (kBatchOf(in_shape) * channels) : 1;
    const int64_t samples = kBatchOf(in_shape);
    for (int64_t sample = 0; sample < samples; ++sample) {
      for (int64_t channel = 0; channel < channels; ++channel) {
        const int64_t base = (sample * channels + channel) * inner;
        float mean = 0.0f;
        for (int64_t unit = 0; unit < inner; ++unit) {
          mean += LoadValue(input, base + unit, dtype);
        }
        mean /= static_cast<float>(inner);
        float variance = 0.0f;
        for (int64_t unit = 0; unit < inner; ++unit) {
          const float centred = LoadValue(input, base + unit, dtype) - mean;
          variance += centred * centred;
        }
        variance /= static_cast<float>(inner);
        const float spread = std::sqrt(variance + kEpsilon);
        for (int64_t unit = 0; unit < inner; ++unit) {
          const float expected =
            (LoadValue(input, base + unit, dtype) - mean) / spread * gamma[channel] + beta[channel];
          const float got = LoadValue(output, base + unit, dtype);
          ASSERT_LE(std::fabs(got - expected), tolerance)
            << "instance_norm differs at sample " << sample << ", channel " << channel << ", unit " << unit;
        }
      }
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

  // A key the registry holds nothing for: the operator is left to the CPU rather than run wrong on the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_InstanceNorm};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The tensors are built as the case names them and never filled: the kernel has
  // to refuse them before it reads them.
  void ExpectRejected(TypeId dtype, const RejectCase &spec) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<InstanceNormParameter *>(malloc(sizeof(InstanceNormParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(InstanceNormParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_InstanceNorm;
    param->epsilon_ = spec.epsilon;

    inputs.push_back(new lite::Tensor(dtype, spec.in_shape, NHWC, lite::Category::CONST_TENSOR));
    for (int64_t statistic = 0; statistic < static_cast<int64_t>(kStatisticCount); ++statistic) {
      inputs.push_back(new lite::Tensor(spec.statistic_dtype, {static_cast<int>(spec.statistic_length)}, NHWC,
                                        lite::Category::CONST_TENSOR));
    }
    outputs.push_back(new lite::Tensor(dtype, spec.out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_InstanceNorm};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    // Nothing is freed here: a creator that turns the kernel down deletes the object it built, and LiteKernel's
    // destructor is what frees the parameter. Freeing it again here is a double free.
    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

 private:
  static int64_t kBatchOf(const std::vector<int> &shape) { return shape[0]; }

  static int64_t Elements(const std::vector<int> &shape) {
    int64_t elements = 1;
    for (int dim : shape) {
      elements *= dim;
    }
    return elements;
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

TEST_F(TestDSP_InstanceNorm, Fp32) { RunNormCase(kNumberTypeFloat32, {kBatch, kChannel, kInner}, kFp32ErrBound); }
// The device's half kernel reads the scale and the shift as half vectors, which the operator hands over in fp32: a
// half graph is left to the CPU rather than given vectors the device would misread.
TEST_F(TestDSP_InstanceNorm, Fp16IsRejected) { ExpectNoKernel(kNumberTypeFloat16); }
// A channel one unit long has no spread of its own: the result is the shift, whatever the activations were.
TEST_F(TestDSP_InstanceNorm, Fp32OneUnitPerChannel) { RunNormCase(kNumberTypeFloat32, {4, kChannel}, kFp32ErrBound); }
// The device indexes the vectors by channel, so a vector of another length would be read past its end.
TEST_F(TestDSP_InstanceNorm, ChannelCountMismatchIsRejected) {
  RejectCase spec;
  spec.statistic_length = kChannel - 1;
  ExpectRejected(kNumberTypeFloat32, spec);
}
// The scale and the shift are read in fp32 whatever the activations are held in.
TEST_F(TestDSP_InstanceNorm, StatisticWidthIsRejected) {
  RejectCase spec;
  spec.statistic_dtype = kNumberTypeFloat16;
  ExpectRejected(kNumberTypeFloat32, spec);
}
TEST_F(TestDSP_InstanceNorm, NegativeEpsilonIsRejected) {
  RejectCase spec;
  spec.epsilon = kNegativeEpsilon;
  ExpectRejected(kNumberTypeFloat32, spec);
}
// Normalization keeps the shape, so an output of another shape is not its result. The two dimensions are swapped, so
// the element count still agrees and only a shape comparison turns the case down.
TEST_F(TestDSP_InstanceNorm, OutputShapeIsRejected) {
  RejectCase spec;
  spec.out_shape = {kBatch, kInner, kChannel};
  ExpectRejected(kNumberTypeFloat32, spec);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
