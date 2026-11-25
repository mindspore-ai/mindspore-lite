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
#include <memory>
#include <utility>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/dropout_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kBothInputs = 2;
constexpr size_t kSingleInput = 1;
constexpr size_t kBothOutputs = 2;
constexpr size_t kSingleOutput = 1;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-3f;
// The keep pattern of a mask: with a cycle of two every other element survives, with a cycle of three it is one
// element in three. Either way the pattern stays visible in the result.
constexpr int kLength = 512;
constexpr int kMaskCycle = 3;
constexpr int kPairCycle = 2;
constexpr float kMaskKept = 1.0f;
constexpr float kMaskZero = 0.0f;
// Input values walk a quarter step through a period of nine, so the products differ element by element and
// every one of them is exact in fp16.
constexpr int kValueCycle = 9;
constexpr int kValueMiddle = 4;
constexpr float kValueStep = 0.25f;
constexpr float kHalfKeepProb = 0.5f;
constexpr float kUnitKeepProb = 1.0f;
constexpr float kZeroKeepProb = 0.0f;
// A keep probability the float range still calls a number, whose reciprocal is not a number at all.
constexpr float kTinyKeepProb = 1.0e-40f;
// A finite non-zero byte pattern, so an output the kernel forgot to clear cannot look like a zero.
constexpr int kStaleFillByte = 0x3c;
// The answer of the element scan when no element disagrees.
constexpr int kNoMismatch = -1;

struct DropoutCase {
  TypeId dtype;
  int length;
  float ratio;
  int mask_cycle;
  float tolerance;
};

class TestDSP_Dropout : public DSPCommonTest {};

lite::Tensor *MakeTensor(TypeId dtype, int length, const std::shared_ptr<DSPAllocator> &allocator) {
  const std::vector<int> shape = {length};
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  (void)memset(tensor->MutableData(), 0, static_cast<size_t>(length) * lite::DataTypeSize(dtype));
  return tensor;
}

// The input walks a quarter step through a period of nine around zero, so every product differs from its
// neighbour and is exact in fp16.
void FillInput(lite::Tensor *tensor) {
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    const float value = (static_cast<float>(static_cast<int>(i % kValueCycle) - kValueMiddle)) * kValueStep;
    if (tensor->data_type() == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[i] = value;
    } else {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[i] = Fp32ToFp16(value);
    }
  }
}

// A mask holds one or zero; a cycle of one keeps every element, which is what an evaluation-mode forward
// pass leaves behind, and anything wider drops the first element of each group.
void FillMask(lite::Tensor *tensor, int cycle) {
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    const float keep = (cycle <= 1 || i % cycle != 0) ? kMaskKept : kMaskZero;
    if (tensor->data_type() == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[i] = keep;
    } else {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[i] = Fp32ToFp16(keep);
    }
  }
}

void FillWithStaleBytes(lite::Tensor *tensor) {
  std::memset(tensor->MutableData(), kStaleFillByte,
              static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(tensor->data_type()));
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc
// rather than new. The keep probability reaches ratio_ the way the Dropout populate function hands it over.
DropoutParameter *MakeParameter(float ratio) {
  auto *param = static_cast<DropoutParameter *>(malloc(sizeof(DropoutParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(DropoutParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_Dropout);
  param->ratio_ = ratio;
  return param;
}

std::vector<float> FloatValues(const lite::Tensor *tensor) {
  std::vector<float> values(static_cast<size_t>(tensor->ElementsNum()), 0.0f);
  if (tensor->data_type() == kNumberTypeFloat16) {
    auto *bits = reinterpret_cast<const uint16_t *>(tensor->data());
    std::transform(bits, bits + values.size(), values.begin(), [](uint16_t value) { return Fp16ToFp32(value); });
    return values;
  }
  auto *data = reinterpret_cast<const float *>(tensor->data());
  values.assign(data, data + values.size());
  return values;
}

// The first element the device disagrees with the reference on, counted from zero, or -1 when every element
// agrees.
int FirstMismatch(const std::vector<float> &got, const std::vector<float> &expected, float tolerance) {
  std::vector<float> error(expected.size());
  std::transform(got.begin(), got.end(), expected.begin(), error.begin(),
                 [](float value, float want) { return std::fabs(value - want); });
  const auto bad = std::find_if(error.begin(), error.end(), [tolerance](float value) { return value > tolerance; });
  return bad == error.end() ? kNoMismatch : static_cast<int>(bad - error.begin());
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype, DropoutParameter *param, lite::InnerContext *ctx) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Dropout};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    return nullptr;
  }
  return creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
}

// One graph of the operator, from tensors to the comparison against the reference.
class DropoutTensors {
 public:
  DropoutTensors(const DropoutCase &item, const std::shared_ptr<DSPAllocator> &allocator) {
    x_ = MakeTensor(item.dtype, item.length, allocator);
    mask_ = MakeTensor(item.dtype, item.length, allocator);
    y_ = MakeTensor(item.dtype, item.length, allocator);
    if (x_ != nullptr && mask_ != nullptr) {
      FillInput(x_);
      FillMask(mask_, item.mask_cycle);
    }
  }

  bool AreUsable() const { return x_ != nullptr && mask_ != nullptr && y_ != nullptr; }

  std::vector<lite::Tensor *> Inputs() const { return {x_, mask_}; }

  std::vector<lite::Tensor *> Outputs(size_t output_count) const {
    const std::vector<lite::Tensor *> all = {y_, mask_};
    return std::vector<lite::Tensor *>(all.begin(), all.begin() + output_count);
  }

  void ClearOutput() const { FillWithStaleBytes(y_); }

  void Release() const {
    delete x_;
    delete mask_;
    delete y_;
  }

  const lite::Tensor *x() const { return x_; }
  const lite::Tensor *mask() const { return mask_; }
  const lite::Tensor *y() const { return y_; }

 private:
  lite::Tensor *x_{nullptr};
  lite::Tensor *mask_{nullptr};
  lite::Tensor *y_{nullptr};
};

void RunDropoutCase(const DropoutCase &item, const std::shared_ptr<DSPAllocator> &allocator) {
  DropoutTensors tensors(item, allocator);
  ASSERT_TRUE(tensors.AreUsable());
  tensors.ClearOutput();
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeParameter(item.ratio);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel(tensors.Inputs(), tensors.Outputs(kSingleOutput), item.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  const float scale = item.ratio >= kUnitKeepProb ? kUnitKeepProb : kUnitKeepProb / item.ratio;
  const auto x_values = FloatValues(tensors.x());
  const auto mask_values = FloatValues(tensors.mask());
  std::vector<float> expected(x_values.size());
  std::transform(x_values.begin(), x_values.end(), mask_values.begin(), expected.begin(),
                 [scale](float value, float keep) { return value * keep * scale; });

  const auto got = FloatValues(tensors.y());
  const int bad = FirstMismatch(got, expected, item.tolerance);
  ASSERT_LT(bad, 0) << "output element " << bad << ": DSP " << got[bad] << " against the reference " << expected[bad];

  delete kernel;
  delete ctx;
  tensors.Release();
}

// The registry answer for a graph built with a given number of tensors, told as a bool so the caller owns the
// cleanup; ASSERT_* has nothing to return from here.
bool DropoutKernelIsRejected(const DropoutCase &item, size_t input_count, size_t output_count,
                             const std::shared_ptr<DSPAllocator> &allocator) {
  DropoutTensors tensors(item, allocator);
  if (!tensors.AreUsable()) {
    tensors.Release();
    return false;
  }
  auto *ctx = new lite::InnerContext;
  auto *param = MakeParameter(item.ratio);
  if (ctx->Init() != lite::RET_OK || param == nullptr) {
    delete ctx;
    free(param);
    tensors.Release();
    return false;
  }
  std::vector<lite::Tensor *> inputs = tensors.Inputs();
  inputs.resize(input_count);
  const auto outputs = tensors.Outputs(output_count);
  // A creator the registry never handed out reaches the caller as a null kernel too, which would let the case
  // pass on an operator nobody registered at all. The creator is looked up first, so only a graph the kernel
  // turned down counts as a refusal.
  const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, item.dtype, NHWC, schema::PrimitiveType_Dropout};
  EXPECT_NE(KernelRegistry::GetInstance()->GetCreator(key), nullptr)
    << "no DSP creator is registered for dtype " << static_cast<int>(item.dtype);
  auto *kernel = CreateKernel(inputs, outputs, item.dtype, param, ctx);
  const bool refused = kernel == nullptr;
  delete kernel;
  delete ctx;
  tensors.Release();
  return refused;
}

DropoutCase MakeCase(TypeId dtype, float ratio, int mask_cycle, float tolerance) {
  return DropoutCase{dtype, kLength, ratio, mask_cycle, tolerance};
}
}  // namespace

TEST_F(TestDSP_Dropout, Fp32_MaskedForward) {
  // Half the elements are kept and scaled back by two, the way the backward pass divides them again.
  InitDSPRuntime();
  RunDropoutCase(MakeCase(kNumberTypeFloat32, kHalfKeepProb, kPairCycle, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_Dropout, Fp16_MaskedForward) {
  InitDSPRuntime();
  RunDropoutCase(MakeCase(kNumberTypeFloat16, kHalfKeepProb, kPairCycle, kFp16ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_Dropout, Fp32_KeepsEverything) {
  // A mask of ones with keep_prob of one leaves the input untouched, which is what the identity case must
  // produce; stale bytes in the output would show up as anything else.
  InitDSPRuntime();
  RunDropoutCase(MakeCase(kNumberTypeFloat32, kUnitKeepProb, 1, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_Dropout, Fp32_DropsEveryThird) {
  // A keep pattern the masked forward case does not cover: two elements in three survive a cycle of three, so a
  // kernel that quietly assumed the halving pattern would disagree here while still passing those cases.
  InitDSPRuntime();
  RunDropoutCase(MakeCase(kNumberTypeFloat32, kHalfKeepProb, kMaskCycle, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_Dropout, RejectsTrainingForm) {
  // Drawing the mask itself, as the training form of the operator does, is a CPU job: the device only applies
  // a mask the graph hands it.
  InitDSPRuntime();
  ASSERT_TRUE(DropoutKernelIsRejected(MakeCase(kNumberTypeFloat32, kHalfKeepProb, kMaskCycle, kFp32ErrBound),
                                      kSingleInput, kBothOutputs, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_Dropout, RejectsRatioWithoutScale) {
  // A keep_prob of zero scales the survivors by an infinite factor, so the node has to be refused at creation.
  InitDSPRuntime();
  ASSERT_TRUE(DropoutKernelIsRejected(MakeCase(kNumberTypeFloat32, kZeroKeepProb, kMaskCycle, kFp32ErrBound),
                                      kBothInputs, kSingleOutput, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_Dropout, RejectsRatioBeyondRepresentableScale) {
  // A probability this small is still a number above zero, which is all the range test can see; it is the
  // reciprocal the device multiplies by that leaves the representable range, and that is what has to stop the
  // node from being built.
  InitDSPRuntime();
  ASSERT_TRUE(DropoutKernelIsRejected(MakeCase(kNumberTypeFloat32, kTinyKeepProb, kMaskCycle, kFp32ErrBound),
                                      kBothInputs, kSingleOutput, allocator_));
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif
