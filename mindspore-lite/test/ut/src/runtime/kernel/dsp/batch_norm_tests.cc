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
#include <cstdint>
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
#include "src/litert/kernel/cpu/nnacl_c/batchnorm_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr float kValueStep = 0.25f;
constexpr int kValueCycle = 7;
constexpr int kValueMiddle = 3;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;
constexpr float kDefaultEpsilon = 1e-3f;
constexpr float kZeroEpsilon = 0.0f;
// The two epsilons no backend has a use for: an overflow and a not-a-number.
constexpr float kInfiniteEpsilon = std::numeric_limits<float>::infinity();
constexpr float kNotANumberEpsilon = std::numeric_limits<float>::quiet_NaN();
// An epsilon that can pull variance plus epsilon across zero, where the square root has no answer.
constexpr float kNegativeEpsilon = -1e-3f;
constexpr float kMeanStep = 0.1f;
constexpr float kMeanShift = 0.3f;
constexpr float kVarianceFloor = 0.2f;
constexpr float kVarianceStep = 0.1f;
// The operator is wired as input, mean, variance.
constexpr size_t kAllInputs = 3;
constexpr size_t kIncompleteInputs = 2;
// The largest dimension whose square still fits in an int, so two of them folded together with a factor of two
// already pass the count of units the device can hold.
constexpr int kFoldedDimension = 46341;
// Two million to the third power is 2^63: the point past which a signed count of units wraps.
constexpr int kWrappingDimension = 2097152;

// The graph a case dresses the operator in. A case names the parts it is about and leaves the rest here, so a
// refusal says which rule it is testing instead of which position in an argument list it landed in. An empty
// out_shape stands for an output carrying the input shape, and the two element counts belong to the refusal
// cases: a run case takes its statistics from the channel axis of its own shape.
struct NormCase {
  TypeId dtype = kNumberTypeFloat32;
  std::vector<int> in_shape;
  std::vector<int> out_shape;
  TypeId out_dtype = kNumberTypeFloat32;
  int64_t mean_elements = 0;
  int64_t variance_elements = 0;
  float epsilon = kDefaultEpsilon;
  bool is_training = false;
  float tolerance = kFp32ErrBound;
  size_t input_count = kAllInputs;
  // Whether the buffers are worth having. A refusal that follows from the shape alone needs none, and a shape
  // that folds past an int is not something to hold in a test.
  bool allocate_data = true;
};
}  // namespace

class TestDSP_BatchNorm : public DSPCommonTest {};

namespace {
lite::Tensor *MakeNormTensor(TypeId dtype, const std::vector<int> &shape,
                             const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  if (dtype == kNumberTypeFloat32) {
    auto *float_data = reinterpret_cast<float *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      float_data[i] = static_cast<float>(static_cast<int>(i) % kValueCycle - kValueMiddle) * kValueStep;
    }
  } else {
    auto *half_data = reinterpret_cast<uint16_t *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      const auto value = static_cast<float>(static_cast<int>(i) % kValueCycle - kValueMiddle) * kValueStep;
      half_data[i] = Fp32ToFp16(value);
    }
  }
  return tensor;
}

// The statistics are one value per channel: a mean that walks through zero and a variance that stays
// positive, so a normalization has something sensible to divide by.
lite::Tensor *MakeStatisticTensor(TypeId dtype, int64_t channel, bool variance,
                                  const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor =
    new lite::Tensor(dtype, std::vector<int>{static_cast<int>(channel)}, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  for (int64_t c = 0; c < channel; ++c) {
    const auto value = variance ? kVarianceFloor + static_cast<float>(c) * kVarianceStep
                                : static_cast<float>(c) * kMeanStep - kMeanShift;
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[c] = value;
    } else {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[c] = Fp32ToFp16(value);
    }
  }
  return tensor;
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc
// rather than new.
BatchNormParameter *MakeBatchNormParameter(float epsilon, bool is_training) {
  auto *param = static_cast<BatchNormParameter *>(malloc(sizeof(BatchNormParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(BatchNormParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_BatchNorm);
  param->epsilon_ = epsilon;
  param->is_training_ = is_training;
  param->momentum_ = 0.9f;
  return param;
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype, BatchNormParameter *param, lite::InnerContext *ctx) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BatchNorm};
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
      values[i] = Fp16ToFp32(data[i]);
    }
    return values;
  }
  auto *data = reinterpret_cast<const float *>(tensor->data());
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = data[i];
  }
  return values;
}

void ReferenceBatchNorm(const std::vector<float> &input, const std::vector<float> &mean,
                        const std::vector<float> &variance, std::vector<float> *output, int channel, float epsilon) {
  for (size_t i = 0; i < output->size(); ++i) {
    const int c = static_cast<int>(i % static_cast<size_t>(channel));
    (*output)[i] = (input[i] - mean[c]) / std::sqrt(variance[c] + epsilon);
  }
}

// binary32 with the sign shifted away: eight exponent bits on top of a twenty-three bit mantissa, and an
// exponent field of all ones is the shape of an overflow or a not-a-number.
constexpr uint32_t kFloatExponentShift = 23;
constexpr uint32_t kFloatExponentField = 0xFF;

// True for a value that stands for a magnitude. Read off the stored bits rather than compared, because the
// kernels are built with -ffast-math and a comparison of a not-a-number is exactly what it rewrites.
bool IsFiniteValue(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return ((bits >> kFloatExponentShift) & kFloatExponentField) != kFloatExponentField;
}

bool MatchesNorm(const lite::Tensor *output, const std::vector<float> &expected, float tolerance, int *bad_index,
                 float *got_value, float *wanted_value) {
  const auto got = FloatValues(output);
  for (size_t i = 0; i < expected.size(); ++i) {
    // A not-a-number loses every comparison there is, so a difference test alone reports it as a match. The
    // value is refused on its own before the difference is looked at.
    if (!IsFiniteValue(got[i]) || std::fabs(got[i] - expected[i]) > tolerance) {
      *bad_index = static_cast<int>(i);
      *got_value = got[i];
      *wanted_value = expected[i];
      return false;
    }
  }
  return true;
}

void RunNormCase(const std::shared_ptr<DSPAllocator> &allocator, const NormCase &norm_case) {
  const int64_t channel = norm_case.in_shape.back();
  auto *input = MakeNormTensor(norm_case.dtype, norm_case.in_shape, allocator);
  ASSERT_NE(input, nullptr);
  auto *mean = MakeStatisticTensor(norm_case.dtype, channel, false, allocator);
  ASSERT_NE(mean, nullptr);
  auto *variance = MakeStatisticTensor(norm_case.dtype, channel, true, allocator);
  ASSERT_NE(variance, nullptr);
  auto *output = new lite::Tensor(norm_case.dtype, norm_case.in_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBatchNormParameter(norm_case.epsilon, norm_case.is_training);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input, mean, variance}, {output}, norm_case.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected(static_cast<size_t>(output->ElementsNum()), 0.0f);
  ReferenceBatchNorm(FloatValues(input), FloatValues(mean), FloatValues(variance), &expected, static_cast<int>(channel),
                     norm_case.epsilon);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesNorm(output, expected, norm_case.tolerance, &bad_index, &got_value, &wanted_value))
    << "output element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  delete input;
  delete mean;
  delete variance;
  delete output;
}

// Builds the tensors a graph would hand the operator, asks the registry for a DSP kernel, and reports
// whether it was refused. The tensors only exist to be refused, so they go back the same way.
bool NormKernelIsRejected(const std::shared_ptr<DSPAllocator> &allocator, const NormCase &norm_case) {
  const std::vector<int> &out_shape = norm_case.out_shape.empty() ? norm_case.in_shape : norm_case.out_shape;
  auto *input = norm_case.allocate_data
                  ? MakeNormTensor(norm_case.dtype, norm_case.in_shape, allocator)
                  : new lite::Tensor(norm_case.dtype, norm_case.in_shape, NHWC, lite::Category::CONST_TENSOR);
  auto *mean = MakeStatisticTensor(norm_case.dtype, norm_case.mean_elements, false, allocator);
  auto *variance = MakeStatisticTensor(norm_case.dtype, norm_case.variance_elements, true, allocator);
  auto *output = new lite::Tensor(norm_case.out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
  auto release = [&input, &mean, &variance, &output]() {
    delete input;
    delete mean;
    delete variance;
    delete output;
  };
  if (input == nullptr || mean == nullptr || variance == nullptr) {
    release();
    return false;
  }
  if (norm_case.allocate_data && output->MallocData(allocator) != lite::RET_OK) {
    release();
    return false;
  }
  auto *ctx = new lite::InnerContext;
  if (ctx->Init() != lite::RET_OK) {
    delete ctx;
    release();
    return false;
  }
  std::vector<lite::Tensor *> inputs = {input, mean, variance};
  inputs.resize(norm_case.input_count);
  auto *param = MakeBatchNormParameter(norm_case.epsilon, false);
  if (param == nullptr) {
    delete ctx;
    release();
    return false;
  }
  auto *kernel = CreateKernel(inputs, {output}, norm_case.dtype, param, ctx);
  const bool refused = kernel == nullptr;
  delete kernel;
  delete ctx;
  release();
  return refused;
}
}  // namespace

TEST_F(TestDSP_BatchNorm, Fp32_ChannelTwo) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp16_ChannelTwo) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.dtype = kNumberTypeFloat16;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.tolerance = kFp16ErrBound;
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_RankTwoRows) {
  // Four units of six channels: everything before the last axis folds into one unit axis, whatever rank
  // the graph wrote it in.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {4, 6};
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_ChannelFour) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {1, 16, 16, 4};
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_LargeEpsilon) {
  // An epsilon this large is felt in the denominator, so it cannot be a rounding detail.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {1, 4, 4, 3};
  norm_case.epsilon = 1e-1f;
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_TrainingFlagIsIgnored) {
  // Lite's own BatchNorm path never looks at the training flag; the training variant is the separate
  // FusedBatchNorm operator. The normalization stays the same either way.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.is_training = true;
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_ZeroEpsilonIsNormalizedAsUsual) {
  // An epsilon of zero is a value a model may export, and it is the variance that keeps the square root away
  // from nothing. The CPU path takes it as it comes, so refusing it here would hand the graph back to the CPU
  // for the want of a guard this operator does not need.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.epsilon = kZeroEpsilon;
  RunNormCase(allocator_, norm_case);
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_ResizeAfterCreationStillHoldsTheContract) {
  // The creator hands back a kernel whose output shape is still unknown and never calls CheckSpecs, and
  // ReSize() only asks the output whether it is settled. Run has to settle the geometry itself.
  InitDSPRuntime();
  const std::vector<int> in_shape = {2, 2, 2, 2};
  auto *input = MakeNormTensor(kNumberTypeFloat32, in_shape, allocator_);
  ASSERT_NE(input, nullptr);
  auto *mean = MakeStatisticTensor(kNumberTypeFloat32, in_shape.back(), false, allocator_);
  ASSERT_NE(mean, nullptr);
  auto *variance = MakeStatisticTensor(kNumberTypeFloat32, in_shape.back(), true, allocator_);
  ASSERT_NE(variance, nullptr);
  auto *output =
    new lite::Tensor(kNumberTypeFloat32, std::vector<int>{-1, -1, -1, -1}, NHWC, lite::Category::CONST_TENSOR);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBatchNormParameter(kDefaultEpsilon, false);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input, mean, variance}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);

  output->set_shape(in_shape);
  ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected(static_cast<size_t>(output->ElementsNum()), 0.0f);
  ReferenceBatchNorm(FloatValues(input), FloatValues(mean), FloatValues(variance), &expected,
                     static_cast<int>(in_shape.back()), kDefaultEpsilon);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesNorm(output, expected, kFp32ErrBound, &bad_index, &got_value, &wanted_value))
    << "output element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  delete input;
  delete mean;
  delete variance;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_MeanCountMismatchIsRejected) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.mean_elements = 3;
  norm_case.variance_elements = 2;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_VarianceCountMismatchIsRejected) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.mean_elements = 2;
  norm_case.variance_elements = 1;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_RankOneInputIsRejected) {
  // With one axis there is nothing to say which dimension carries the channels.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {16};
  norm_case.mean_elements = 16;
  norm_case.variance_elements = 16;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_TwoInputsAreRejected) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.mean_elements = 2;
  norm_case.variance_elements = 2;
  norm_case.input_count = kIncompleteInputs;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_OutputShapeChangeIsRejected) {
  // Normalization changes nothing about where an element sits.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.out_shape = {2, 2, 2, 3};
  norm_case.mean_elements = 2;
  norm_case.variance_elements = 2;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_DtypeMixIsRejected) {
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.out_dtype = kNumberTypeFloat16;
  norm_case.mean_elements = 2;
  norm_case.variance_elements = 2;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_NonFiniteEpsilonIsRejected) {
  // An overflow of an epsilon leaves the device dividing by an infinite square root, and a value that is not a
  // number answers no comparison at all. Both are refused on their stored bits, which is the only reading of
  // the check that survives the -ffast-math these kernels are compiled with: a finiteness test folds to a
  // constant there, and an inverted comparison becomes the plain one it was written to escape.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.mean_elements = 2;
  norm_case.variance_elements = 2;
  norm_case.epsilon = kInfiniteEpsilon;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  norm_case.epsilon = kNotANumberEpsilon;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_NegativeEpsilonIsRejected) {
  // A negative epsilon can pull variance plus epsilon across zero, where the square root has no answer to give.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, 2, 2, 2};
  norm_case.mean_elements = 2;
  norm_case.variance_elements = 2;
  norm_case.epsilon = kNegativeEpsilon;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_FoldedUnitsPastIntRangeAreRejected) {
  // The device counts the units an input folds into with an int, so a shape whose axes before the channel
  // multiply past that cannot be put in front of it. No buffers are given: the answer follows from the shape.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {2, kFoldedDimension, kFoldedDimension, 4};
  norm_case.mean_elements = 4;
  norm_case.variance_elements = 4;
  norm_case.allocate_data = false;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_WrappingUnitProductIsRejected) {
  // The bound belongs before the multiplication rather than after it. Three axes of two million are a product
  // of 2^63, which a signed count wraps into the negative range, and a limit read off that wrapped value
  // reports room to spare. Folded away here at the second axis, where the running product already passes what
  // the last one could still be multiplied by.
  InitDSPRuntime();
  NormCase norm_case;
  norm_case.in_shape = {kWrappingDimension, kWrappingDimension, kWrappingDimension, 4};
  norm_case.mean_elements = 4;
  norm_case.variance_elements = 4;
  norm_case.allocate_data = false;
  ASSERT_TRUE(NormKernelIsRejected(allocator_, norm_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_BatchNorm, Fp32_ResizeToBrokenGeometryFailsInRun) {
  // A resized graph can skip Prepare, and ReSize only asks whether the output still holds -1, so the
  // statistics that stopped matching the channels have to be caught by Run.
  InitDSPRuntime();
  const std::vector<int> in_shape = {2, 2, 2, 2};
  auto *input = MakeNormTensor(kNumberTypeFloat32, in_shape, allocator_);
  ASSERT_NE(input, nullptr);
  auto *mean = MakeStatisticTensor(kNumberTypeFloat32, in_shape.back(), false, allocator_);
  ASSERT_NE(mean, nullptr);
  auto *variance = MakeStatisticTensor(kNumberTypeFloat32, in_shape.back(), true, allocator_);
  ASSERT_NE(variance, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, in_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeBatchNormParameter(kDefaultEpsilon, false);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input, mean, variance}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());

  mean->set_shape(std::vector<int>{1});
  ASSERT_EQ(lite::RET_OK, mean->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  delete input;
  delete mean;
  delete variance;
  delete output;
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
