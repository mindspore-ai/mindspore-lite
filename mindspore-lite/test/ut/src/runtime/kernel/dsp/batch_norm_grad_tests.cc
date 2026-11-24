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

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/batch_norm_parameter.h"
#include "src/litert/kernel/cpu/nnacl_c/base/cast_base.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kXDim = 0;
constexpr size_t kDyDim = 1;
constexpr size_t kScaleDim = 2;
constexpr size_t kMeanDim = 3;
constexpr size_t kVarDim = 4;
constexpr size_t kReserveDim = 5;
constexpr size_t kDxDim = 0;
constexpr size_t kDscaleDim = 0;
constexpr size_t kDbiasDim = 1;
constexpr size_t kAllInputs = 6;
constexpr size_t kIncompleteInputs = 5;
constexpr size_t kAllOutputs = 3;
constexpr size_t kIncompleteOutputs = 2;
constexpr float kFp32ErrBound = 1e-3f;
constexpr float kFp16ErrBound = 2e-2f;
constexpr float kDefaultEpsilon = 1e-3f;
constexpr float kZeroEpsilon = 0.0f;
// The shapes of value that are numbers in name only: an overflow and a not-a-number.
constexpr float kInfiniteEpsilon = std::numeric_limits<float>::infinity();
constexpr float kNotANumber = std::numeric_limits<float>::quiet_NaN();
constexpr float kMeanStep = 0.1f;
constexpr float kMeanShift = 0.3f;
constexpr float kVarianceFloor = 0.2f;
constexpr float kVarianceStep = 0.1f;
constexpr float kScaleStep = 0.5f;
constexpr int kValueStep = 3;
constexpr int kValueCycle = 11;
constexpr int kValueMiddle = 5;
// A finite non-zero byte pattern, so an output the kernel forgot to clear cannot look like a zero.
constexpr int kStaleFillByte = 0x3c;
// The gradient of a channel that cancelled out, and the value one channel is worth when nothing moved.
constexpr float kZeroGradient = 0.0f;
constexpr float kUnitValue = 1.0f;
// A variance that leaves the epsilon to guard the whole square root on its own.
constexpr float kZeroVariance = 0.0f;
// Sized so that the reciprocal variance comes out just under 2048, which is the point where the mantissa
// digits run over the top and the rounding has to step the exponent.
constexpr float kCarryEpsilon = 2.3848e-7f;
constexpr float kCarryGradient = 1.2e-3f;
// An epsilon small enough that the reciprocal variance it implies escapes the normal half range.
constexpr float kTinyEpsilon = 1e-11f;
// The geometry of the hand-computed case: eight units of one channel whose mean is zero, so the ramp and the
// alternating gradient sum to values that can be written down.
constexpr int kProbeUnits = 8;
constexpr float kProbeVariance = 4.0f;
constexpr float kProbeSum = 12.0f;
constexpr float kProbeBiasSum = 4.0f;
// The least distance between what the device folds and what the CPU folds for that term.
constexpr float kDeviceStepGap = 0.1f;
}  // namespace

// Everything one graph of this operator needs, so a case states the shapes once and both the kernel and
// the reference read the same numbers.
struct GradGraph {
  std::vector<int> x_shape;
  std::vector<int> dy_shape;
  std::vector<int> dx_shape;
  int mean_elements;
  int scale_elements;
  int variance_elements;
  TypeId dtype;
  TypeId output_dtype;
  float epsilon;
  bool is_training;
  size_t input_count;
  size_t output_count;
};

class TestDSP_BatchNormGrad : public DSPCommonTest {};

namespace {
// Half values are stored in the tensors the way the device expects them, as a 16-bit pattern. Reading and
// writing that pattern is nnacl's job, not the test's: cast_base converts in both directions and is already
// linked into this binary. Narrowing goes through Float32ToFloat16_; widening goes through ShortToFloat32,
// which is what a call of Fp16ToFloat32(&bits, &value, 1) is nothing but a loop over. Both round the way the
// tests' old helper did -- widening was checked to agree bit for bit across all 65536 patterns -- but narrowing
// flushes a magnitude below the smallest normal half to zero instead of encoding it as a subnormal. Nothing in
// this file asks the converter for such a value: the tensors carry the generated cycle, the per-channel means,
// variances and scales, and the edge a case names, all of them ordinary half numbers, while an epsilon that
// small travels in the parameter as a float and never passes through here.
uint16_t ToHalfBits(float value) { return ::Float32ToFloat16_(value); }

float FromHalfBits(uint16_t bits) { return ::ShortToFloat32(bits); }

lite::Tensor *MakeValueTensor(TypeId dtype, const std::vector<int> &shape, int seed,
                              const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    const auto value = static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) *
                       static_cast<float>(kValueStep) / static_cast<float>(kValueCycle);
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[i] = value;
    } else {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[i] = ToHalfBits(value);
    }
  }
  return tensor;
}

// One value per channel, of the kind a trained layer leaves behind.
lite::Tensor *MakeChannelVector(TypeId dtype, int64_t elements, int kind,
                                const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor =
    new lite::Tensor(dtype, std::vector<int>{static_cast<int>(elements)}, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  for (int64_t c = 0; c < elements; ++c) {
    float value = 0.0f;
    if (kind == kMeanDim) {
      value = static_cast<float>(c) * kMeanStep - kMeanShift;
    } else if (kind == kVarDim) {
      value = kVarianceFloor + static_cast<float>(c) * kVarianceStep;
    } else {
      value = 1.0f + static_cast<float>(c) * kScaleStep;
    }
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[c] = value;
    } else {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[c] = ToHalfBits(value);
    }
  }
  return tensor;
}

void FillWithStaleBytes(lite::Tensor *tensor) {
  std::memset(tensor->MutableData(), kStaleFillByte,
              static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(tensor->data_type()));
}

// Replaces every element with one value, so a case can put the graph exactly on the edge it is about.
void FillTensorWith(lite::Tensor *tensor, float value) {
  const auto count = tensor->ElementsNum();
  if (tensor->data_type() == kNumberTypeFloat32) {
    auto *data = reinterpret_cast<float *>(tensor->MutableData());
    std::fill(data, data + count, value);
    return;
  }
  auto *half = reinterpret_cast<uint16_t *>(tensor->MutableData());
  std::fill(half, half + count, ToHalfBits(value));
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc
// rather than new.
BNGradParameter *MakeBnGradParameter(float epsilon, bool is_training) {
  auto *param = static_cast<BNGradParameter *>(malloc(sizeof(BNGradParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(BNGradParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_BatchNormGrad);
  param->epsilon_ = epsilon;
  param->is_training_ = is_training;
  return param;
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype, BNGradParameter *param, lite::InnerContext *ctx) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BatchNormGrad};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    free(param);
    return nullptr;
  }
  return creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
}

std::vector<float> FloatValues(const lite::Tensor *tensor) {
  std::vector<float> values(static_cast<size_t>(tensor->ElementsNum()), 0.0f);
  if (tensor->data_type() == kNumberTypeFloat16) {
    auto *data = reinterpret_cast<const uint16_t *>(tensor->data());
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = FromHalfBits(data[i]);
    }
    return values;
  }
  auto *data = reinterpret_cast<const float *>(tensor->data());
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = data[i];
  }
  return values;
}

// The channel gradients collect what the windows of the forward normalization touched, and the input
// gradient then follows from them. N is the number of units the batch folded into the channel axis.
//
// The scale gradient finishes with the reciprocal standard deviation, which is how the CPU backward ends its
// accumulation and what the device writes on its own. What the two fold into the input gradient differs: the
// CPU takes the normalized value against that finished scale gradient, the device takes the centered one, so
// the correction term carries one step of invar less there. Fp32_TrainingCorrectionFollowsTheDeviceStep
// measures the difference instead of letting it hide inside a tolerance.
void ReferenceBnGrad(const std::vector<float> &x, const std::vector<float> &grad, const std::vector<float> &mean,
                     const std::vector<float> &variance, const std::vector<float> &scale, int channel, int units,
                     float epsilon, bool is_training, std::vector<float> *input_grad, std::vector<float> *scale_grad,
                     std::vector<float> *bias_grad) {
  std::vector<float> invar(static_cast<size_t>(channel), 0.0f);
  for (int c = 0; c < channel; ++c) {
    invar[c] = 1.0f / std::sqrt(variance[c] + epsilon);
  }
  std::fill(scale_grad->begin(), scale_grad->end(), 0.0f);
  std::fill(bias_grad->begin(), bias_grad->end(), 0.0f);
  for (int i = 0; i < units; ++i) {
    for (int c = 0; c < channel; ++c) {
      const size_t index = static_cast<size_t>(i) * channel + c;
      (*bias_grad)[c] += grad[index];
      (*scale_grad)[c] += grad[index] * (x[index] - mean[c]);
    }
  }
  for (int c = 0; c < channel; ++c) {
    (*scale_grad)[c] *= invar[c];
  }
  const auto count = static_cast<float>(units);
  for (int i = 0; i < units; ++i) {
    for (int c = 0; c < channel; ++c) {
      const size_t index = static_cast<size_t>(i) * channel + c;
      auto value = grad[index];
      if (is_training) {
        value -= (*bias_grad)[c] / count + (x[index] - mean[c]) * (*scale_grad)[c] / count;
      }
      (*input_grad)[index] = value * scale[c] * invar[c];
    }
  }
}

bool MatchesValues(const std::vector<float> &got, const std::vector<float> &expected, float tolerance, int *bad_index,
                   float *got_value, float *wanted_value) {
  for (size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(got[i] - expected[i]) > tolerance) {
      *bad_index = static_cast<int>(i);
      *got_value = got[i];
      *wanted_value = expected[i];
      return false;
    }
  }
  return true;
}

// Asks the registry for the kernel of one graph and hands back the tensors that go with it.
class GradGraphTensors {
 public:
  GradGraphTensors(const GradGraph &graph, const std::shared_ptr<DSPAllocator> &allocator)
      : allocator_(allocator),
        x_(MakeValueTensor(graph.dtype, graph.x_shape, 0, allocator)),
        dy_(MakeValueTensor(graph.dtype, graph.dy_shape, 1, allocator)),
        scale_(MakeChannelVector(graph.dtype, graph.scale_elements, kScaleDim, allocator)),
        mean_(MakeChannelVector(graph.dtype, graph.mean_elements, kMeanDim, allocator)),
        variance_(MakeChannelVector(graph.dtype, graph.variance_elements, kVarDim, allocator)),
        reserve_(MakeValueTensor(kNumberTypeFloat32, std::vector<int>{1}, 0, allocator)),
        dx_(new lite::Tensor(graph.output_dtype, graph.dx_shape, NHWC, lite::Category::CONST_TENSOR)),
        dscale_(new lite::Tensor(graph.output_dtype, std::vector<int>{graph.x_shape.back()}, NHWC,
                                 lite::Category::CONST_TENSOR)),
        dbias_(new lite::Tensor(graph.output_dtype, std::vector<int>{graph.x_shape.back()}, NHWC,
                                lite::Category::CONST_TENSOR)) {}

  bool AreUsable() const {
    if (x_ == nullptr || dy_ == nullptr || scale_ == nullptr || mean_ == nullptr || variance_ == nullptr ||
        reserve_ == nullptr) {
      return false;
    }
    return dx_->MallocData(allocator_) == lite::RET_OK && dscale_->MallocData(allocator_) == lite::RET_OK &&
           dbias_->MallocData(allocator_) == lite::RET_OK;
  }

  std::vector<lite::Tensor *> Inputs(size_t count) const {
    std::vector<lite::Tensor *> all = {dy_, x_, scale_, mean_, variance_, reserve_};
    all.resize(count);
    return all;
  }

  std::vector<lite::Tensor *> Outputs(size_t count) const {
    std::vector<lite::Tensor *> all = {dx_, dscale_, dbias_};
    all.resize(count);
    return all;
  }

  void ClearOutputs() const {
    FillWithStaleBytes(dx_);
    FillWithStaleBytes(dscale_);
    FillWithStaleBytes(dbias_);
  }

  void Release() const {
    delete x_;
    delete dy_;
    delete scale_;
    delete mean_;
    delete variance_;
    delete reserve_;
    delete dx_;
    delete dscale_;
    delete dbias_;
  }

  std::shared_ptr<DSPAllocator> allocator_{};
  lite::Tensor *x_{nullptr};
  lite::Tensor *dy_{nullptr};
  lite::Tensor *scale_{nullptr};
  lite::Tensor *mean_{nullptr};
  lite::Tensor *variance_{nullptr};
  lite::Tensor *reserve_{nullptr};
  lite::Tensor *dx_{nullptr};
  lite::Tensor *dscale_{nullptr};
  lite::Tensor *dbias_{nullptr};
};

GradGraph MakeGraph(const std::vector<int> &x_shape, TypeId dtype) {
  const int channel = x_shape.back();
  return GradGraph{x_shape, x_shape, x_shape,         channel, channel,    channel,
                   dtype,   dtype,   kDefaultEpsilon, false,   kAllInputs, kAllOutputs};
}

bool GradKernelIsRejected(const GradGraph &graph, const std::shared_ptr<DSPAllocator> &allocator) {
  GradGraphTensors tensors(graph, allocator);
  if (!tensors.AreUsable()) {
    tensors.Release();
    return false;
  }
  auto *ctx = new lite::InnerContext;
  auto *param = MakeBnGradParameter(graph.epsilon, graph.is_training);
  if (ctx->Init() != lite::RET_OK || param == nullptr) {
    delete ctx;
    free(param);
    tensors.Release();
    return false;
  }
  auto *kernel =
    CreateKernel(tensors.Inputs(graph.input_count), tensors.Outputs(graph.output_count), graph.dtype, param, ctx);
  const bool refused = kernel == nullptr;
  delete kernel;
  delete ctx;
  tensors.Release();
  return refused;
}

// Runs one graph over tensors the case has already laid out, and checks the three gradients against the
// reference that reads the very same tensors back.
void RunFilledGradCase(const GradGraph &graph, GradGraphTensors *tensors, float tolerance) {
  const int channel = graph.x_shape.back();
  int units = 1;
  for (size_t dim = 0; dim + 1 < graph.x_shape.size(); ++dim) {
    units *= graph.x_shape[dim];
  }
  ASSERT_TRUE(tensors->AreUsable());
  tensors->ClearOutputs();
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(graph.epsilon, graph.is_training);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(tensors->Inputs(graph.input_count), tensors->Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected_dx(static_cast<size_t>(tensors->dx_->ElementsNum()), 0.0f);
  std::vector<float> expected_scale(static_cast<size_t>(channel), 0.0f);
  std::vector<float> expected_bias(static_cast<size_t>(channel), 0.0f);
  ReferenceBnGrad(FloatValues(tensors->x_), FloatValues(tensors->dy_), FloatValues(tensors->mean_),
                  FloatValues(tensors->variance_), FloatValues(tensors->scale_), channel, units, graph.epsilon,
                  graph.is_training, &expected_dx, &expected_scale, &expected_bias);

  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesValues(FloatValues(tensors->dx_), expected_dx, tolerance, &bad_index, &got_value, &wanted_value))
    << "input gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;
  ASSERT_TRUE(
    MatchesValues(FloatValues(tensors->dscale_), expected_scale, tolerance, &bad_index, &got_value, &wanted_value))
    << "scale gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;
  ASSERT_TRUE(
    MatchesValues(FloatValues(tensors->dbias_), expected_bias, tolerance, &bad_index, &got_value, &wanted_value))
    << "bias gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  tensors->Release();
}

void RunGradCase(const GradGraph &graph, float tolerance, const std::shared_ptr<DSPAllocator> &allocator) {
  GradGraphTensors tensors(graph, allocator);
  tensors.allocator_ = allocator;
  RunFilledGradCase(graph, &tensors, tolerance);
}
}  // namespace

TEST_F(TestDSP_BatchNormGrad, Fp32_Inference) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  RunGradCase(graph, kFp32ErrBound, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp16_Inference) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat16);
  RunGradCase(graph, kFp16ErrBound, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_Training) {
  // With the training flag the input gradient also carries the two channel gradients folded back over
  // the units.
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.is_training = true;
  RunGradCase(graph, kFp32ErrBound, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp16_Training) {
  // Half precision with the training flag, so the folded back channel gradients travel through the same two
  // steps of invar the float case checks, on the encoding that has ten digits to do it with.
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat16);
  graph.is_training = true;
  RunGradCase(graph, kFp16ErrBound, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_TrainingMoreUnits) {
  InitDSPRuntime();
  auto graph = MakeGraph({1, 8, 8, 4}, kNumberTypeFloat32);
  graph.is_training = true;
  RunGradCase(graph, kFp32ErrBound, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_RankTwoRows) {
  InitDSPRuntime();
  auto graph = MakeGraph({4, 6}, kNumberTypeFloat32);
  RunGradCase(graph, kFp32ErrBound, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_ResizeAfterCreationStillHoldsTheContract) {
  // The creator hands back a kernel whose output shape is still unknown and never calls CheckSpecs, and
  // ReSize() only asks the output whether it is settled. Run has to settle the geometry itself.
  InitDSPRuntime();
  const std::vector<int> in_shape = {2, 2, 2, 2};
  auto graph = MakeGraph(in_shape, kNumberTypeFloat32);
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(kDefaultEpsilon, false);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(tensors.Inputs(graph.input_count), tensors.Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);

  // The second output settles first, which is enough for ReSize to call the graph done.
  tensors.dscale_->set_shape(std::vector<int>{2});
  ASSERT_EQ(lite::RET_OK, tensors.dscale_->MallocData(allocator_));
  tensors.dbias_->set_shape(std::vector<int>{2});
  ASSERT_EQ(lite::RET_OK, tensors.dbias_->MallocData(allocator_));
  tensors.dx_->set_shape(in_shape);
  ASSERT_EQ(lite::RET_OK, tensors.dx_->MallocData(allocator_));
  tensors.ClearOutputs();
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected_dx(static_cast<size_t>(tensors.dx_->ElementsNum()), 0.0f);
  std::vector<float> expected_scale(2, 0.0f);
  std::vector<float> expected_bias(2, 0.0f);
  ReferenceBnGrad(FloatValues(tensors.x_), FloatValues(tensors.dy_), FloatValues(tensors.mean_),
                  FloatValues(tensors.variance_), FloatValues(tensors.scale_), 2, 8, kDefaultEpsilon, false,
                  &expected_dx, &expected_scale, &expected_bias);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(
    MatchesValues(FloatValues(tensors.dx_), expected_dx, kFp32ErrBound, &bad_index, &got_value, &wanted_value))
    << "input gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  tensors.Release();
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_ZeroEpsilonIsRejected) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.epsilon = kZeroEpsilon;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_NonFiniteEpsilonIsRejected) {
  // An epsilon of infinity passes a check for a positive number on its own, and one that is not a number
  // passes no check at all. Both are refused here by comparisons neither shape can satisfy, because the
  // reciprocal variance they imply is either nothing at all or whatever the square root left behind.
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.epsilon = kInfiniteEpsilon;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  graph.epsilon = kNotANumber;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_VarianceThatIsNotANumberIsRejected) {
  // A variance that is not a number carries no comparison that holds, so the reciprocal variance built on it
  // would be handed to the device as a reciprocal of nothing at all. The refusal reads the stored bits of the
  // guarded variance, which a not-a-number cannot make look like a large value.
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  FillTensorWith(tensors.variance_, kNotANumber);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(graph.epsilon, graph.is_training);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(tensors.Inputs(graph.input_count), tensors.Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  tensors.Release();
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_FiveInputsAreRejected) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.input_count = kIncompleteInputs;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_TwoOutputsAreRejected) {
  // Without a place for both channel gradients there is nothing complete to compute.
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.output_count = kIncompleteOutputs;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_MeanCountMismatchIsRejected) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.mean_elements = 3;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_GradientShapeMismatchIsRejected) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.dy_shape = std::vector<int>{2, 2, 2, 3};
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_OutputDtypeChangeIsRejected) {
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat32);
  graph.output_dtype = kNumberTypeFloat16;
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_RankOneInputIsRejected) {
  InitDSPRuntime();
  auto graph = MakeGraph({8}, kNumberTypeFloat32);
  ASSERT_TRUE(GradKernelIsRejected(graph, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_WidenedAfterPrepareResizesBuffer) {
  // The reciprocal variance buffer is built for the channel count of the first run. A later run whose
  // channel axis grew has to be given a buffer of its own size rather than the one left from before.
  InitDSPRuntime();
  const std::vector<int> narrow_shape = {2, 2, 2, 2};
  auto graph = MakeGraph(narrow_shape, kNumberTypeFloat32);
  GradGraphTensors narrow(graph, allocator_);
  ASSERT_TRUE(narrow.AreUsable());
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(kDefaultEpsilon, false);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(narrow.Inputs(graph.input_count), narrow.Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  // The same kernel now sees a wider channel axis, with the tensors replaced the way a resized graph does.
  const std::vector<int> wide_shape = {1, 2, 2, 8};
  GradGraphTensors wide(MakeGraph(wide_shape, kNumberTypeFloat32), allocator_);
  ASSERT_TRUE(wide.AreUsable());
  wide.ClearOutputs();
  kernel->set_in_tensors(wide.Inputs(graph.input_count));
  kernel->set_out_tensors(wide.Outputs(graph.output_count));
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  const int wide_channel = wide_shape.back();
  std::vector<float> expected_dx(static_cast<size_t>(wide.dx_->ElementsNum()), 0.0f);
  std::vector<float> expected_scale(static_cast<size_t>(wide_channel), 0.0f);
  std::vector<float> expected_bias(static_cast<size_t>(wide_channel), 0.0f);
  ReferenceBnGrad(FloatValues(wide.x_), FloatValues(wide.dy_), FloatValues(wide.mean_), FloatValues(wide.variance_),
                  FloatValues(wide.scale_), wide_channel, 4, kDefaultEpsilon, false, &expected_dx, &expected_scale,
                  &expected_bias);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesValues(FloatValues(wide.dx_), expected_dx, kFp32ErrBound, &bad_index, &got_value, &wanted_value))
    << "input gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;
  ASSERT_TRUE(
    MatchesValues(FloatValues(wide.dscale_), expected_scale, kFp32ErrBound, &bad_index, &got_value, &wanted_value))
    << "scale gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;
  ASSERT_TRUE(
    MatchesValues(FloatValues(wide.dbias_), expected_bias, kFp32ErrBound, &bad_index, &got_value, &wanted_value))
    << "bias gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  wide.Release();
  narrow.Release();
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_ResizeToBrokenGeometryFailsInRun) {
  // A resized graph can skip Prepare, and ReSize only asks whether the outputs still hold -1, so the
  // channel vectors that stopped matching the channels have to be caught by Run.
  InitDSPRuntime();
  const std::vector<int> in_shape = {2, 2, 2, 2};
  auto graph = MakeGraph(in_shape, kNumberTypeFloat32);
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(kDefaultEpsilon, false);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(tensors.Inputs(graph.input_count), tensors.Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());

  tensors.variance_->set_shape(std::vector<int>{1});
  ASSERT_EQ(lite::RET_OK, tensors.variance_->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  tensors.Release();
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp16_CancelledChannelGradientStaysZero) {
  // The channel gradients are collected by addition, so a channel that cancels out to nothing is a normal
  // outcome. Nothing is allowed to be left in the output buffer from an earlier run for it, and a half with an
  // empty exponent field is the one shape an encoder built out of exponent arithmetic gets wrong.
  InitDSPRuntime();
  auto graph = MakeGraph({2, 2, 2, 2}, kNumberTypeFloat16);
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  FillTensorWith(tensors.dy_, kZeroGradient);
  RunFilledGradCase(graph, &tensors, kFp16ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp16_ReciprocalVarianceCarryStepsTheExponent) {
  // With nothing but the epsilon under the square root, the reciprocal variance lands just under 2048. The
  // ten digits binary16 keeps round up over the top there, and the carry belongs to the exponent: thrown
  // away, the kernel hands the device 1024 instead of 2048 and every gradient comes out halved.
  InitDSPRuntime();
  auto graph = MakeGraph({1, 1, 8, 4}, kNumberTypeFloat16);
  graph.epsilon = kCarryEpsilon;
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  FillTensorWith(tensors.variance_, kZeroVariance);
  FillTensorWith(tensors.mean_, kZeroGradient);
  FillTensorWith(tensors.x_, kUnitValue);
  FillTensorWith(tensors.scale_, kUnitValue);
  FillTensorWith(tensors.dy_, kCarryGradient);
  RunFilledGradCase(graph, &tensors, kFp16ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp16_ReciprocalVarianceBeyondHalfRangeIsRejected) {
  // A reciprocal variance the half table cannot hold as a normal number is refused before the device is
  // launched: written as a subnormal it would lose its digits, and as zero it would silently drop the whole
  // normalization step. An epsilon small enough to push the reciprocal past 65504 is the way there.
  InitDSPRuntime();
  auto graph = MakeGraph({1, 1, 8, 4}, kNumberTypeFloat16);
  graph.epsilon = kTinyEpsilon;
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  FillTensorWith(tensors.variance_, kZeroVariance);
  FillTensorWith(tensors.mean_, kZeroGradient);
  FillTensorWith(tensors.x_, kUnitValue);
  FillTensorWith(tensors.scale_, kUnitValue);
  FillTensorWith(tensors.dy_, kUnitValue);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(graph.epsilon, graph.is_training);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(tensors.Inputs(graph.input_count), tensors.Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  tensors.Release();
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNormGrad, Fp32_TrainingCorrectionFollowsTheDeviceStep) {
  // Hand-computable geometry: eight units, one channel, mean 0, variance 4 so the reciprocal standard deviation
  // is a half, and a gradient that leaves the scale gradient far from nothing. The device folds the centered
  // value against that finished scale gradient where the CPU folds the normalized one, so the two differ by a
  // whole step of invar in this term. Asserting the device value pins the difference down: a device library
  // that starts folding the normalized value makes this case fail instead of quietly agreeing.
  InitDSPRuntime();
  auto graph = MakeGraph({1, 1, 8, 1}, kNumberTypeFloat32);
  graph.is_training = true;
  graph.epsilon = kDefaultEpsilon;
  GradGraphTensors tensors(graph, allocator_);
  ASSERT_TRUE(tensors.AreUsable());
  const float ramp[kProbeUnits] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  const float gradient[kProbeUnits] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f};
  auto *x_data = reinterpret_cast<float *>(tensors.x_->MutableData());
  auto *grad_data = reinterpret_cast<float *>(tensors.dy_->MutableData());
  for (int i = 0; i < kProbeUnits; ++i) {
    x_data[i] = ramp[i];
    grad_data[i] = gradient[i];
  }
  FillTensorWith(tensors.mean_, kZeroGradient);
  FillTensorWith(tensors.variance_, kProbeVariance);
  FillTensorWith(tensors.scale_, kUnitValue);
  tensors.ClearOutputs();

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBnGradParameter(graph.epsilon, graph.is_training);
  ASSERT_NE(param, nullptr);
  auto *kernel =
    CreateKernel(tensors.Inputs(graph.input_count), tensors.Outputs(graph.output_count), graph.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  const std::vector<float> input_grad = FloatValues(tensors.dx_);
  const std::vector<float> scale_grad = FloatValues(tensors.dscale_);
  const auto count = static_cast<float>(kProbeUnits);
  const float invar = 1.0f / std::sqrt(kProbeVariance + kDefaultEpsilon);
  // The scale gradient arrives with the reciprocal standard deviation already folded into it.
  EXPECT_NEAR(kProbeSum * invar, scale_grad[0], kFp32ErrBound);
  // The third unit has no gradient of its own, so the correction term is all that reaches it.
  const float device_step = (0.0f - kProbeBiasSum / count - ramp[3] * kProbeSum * invar / count) * invar;
  const float cpu_step = (0.0f - kProbeBiasSum / count - ramp[3] * kProbeSum * invar * invar / count) * invar;
  EXPECT_NEAR(device_step, input_grad[3], kFp32ErrBound);
  EXPECT_GT(std::fabs(input_grad[3] - cpu_step), kDeviceStepGap);

  delete kernel;
  delete ctx;
  tensors.Release();
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
