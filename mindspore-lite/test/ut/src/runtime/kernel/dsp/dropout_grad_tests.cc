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
constexpr size_t kDyIdx = 0;
constexpr size_t kMaskIdx = 1;
constexpr size_t kDxIdx = 0;
constexpr size_t kBothInputs = 2;
constexpr size_t kSingleInput = 1;
constexpr size_t kSingleOutput = 1;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-3f;
// One element in three carries no gradient, which leaves the mask visible in the result.
constexpr int kLength = 512;
constexpr int kMaskCycle = 3;
constexpr float kMaskKept = 1.0f;
constexpr float kMaskZero = 0.0f;
// The gradient walks a quarter step through a period of nine around zero, so every product differs from its
// neighbour and is exact in fp16.
constexpr int kValueCycle = 9;
constexpr int kValueMiddle = 4;
constexpr float kValueStep = 0.25f;
constexpr float kHalfKeepProb = 0.5f;
constexpr float kUnitKeepProb = 1.0f;
constexpr float kOutOfRangeKeepProb = 1.5f;
// The scaling the backward pass owes the survivors, written as the number itself: 1 / 0.5 is two and an
// evaluation-mode pass of one leaves the gradient alone. Deriving it from the ratio inside the test would have
// the reference and the kernel agree by construction.
constexpr float kHalfScale = 2.0f;
constexpr float kUnitScale = 1.0f;
// A mask the graph hands over in the wrong shape or the wrong type, which the kernel has to notice before it
// lets the device walk three buffers with one length.
constexpr TypeId kMaskAsIntegers = kNumberTypeInt32;
constexpr int kShortMaskLength = 128;
// A finite non-zero byte pattern, so an output the kernel forgot to clear cannot look like a zero.
constexpr int kStaleFillByte = 0x3c;
// The answer of the element scan when no element disagrees.
constexpr int kNoMismatch = -1;

struct GradCase {
  TypeId dtype;
  int length;
  float ratio;
  float scale;
  int mask_cycle;
  float tolerance;
  TypeId mask_dtype;
  int mask_length;
};

class TestDSP_DropoutGrad : public DSPCommonTest {};

lite::Tensor *MakeTensor(TypeId dtype, int length, const std::shared_ptr<DSPAllocator> &allocator) {
  const std::vector<int> shape = {length};
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  // A successful MallocData can still hand back no address when the device runs out of memory, and the filling
  // below writes through it: an EXPECT would only log and let the memset dereference nullptr.
  if (tensor->MallocData(allocator) != lite::RET_OK || tensor->MutableData() == nullptr) {
    delete tensor;
    return nullptr;
  }
  (void)memset(tensor->MutableData(), 0, static_cast<size_t>(length) * lite::DataTypeSize(dtype));
  return tensor;
}

void FillGradient(lite::Tensor *tensor) {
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

void FillMask(lite::Tensor *tensor, int cycle) {
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    // A cycle of one keeps every element, which is what an evaluation-mode forward pass leaves behind.
    const float keep = (cycle <= 1 || i % cycle != kMaskIdx) ? kMaskKept : kMaskZero;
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
// rather than new. The keep probability reaches ratio_ the way the Dropout populate function hands it over,
// and the gradient reads the very same parameter.
DropoutParameter *MakeParameter(float ratio) {
  auto *param = static_cast<DropoutParameter *>(malloc(sizeof(DropoutParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(DropoutParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_DropoutGrad);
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
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_DropoutGrad};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    return nullptr;
  }
  return creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
}

// One graph of the operator: the gradient the loss handed back, and the mask the forward pass produced.
class GradTensors {
 public:
  GradTensors(const GradCase &item, const std::shared_ptr<DSPAllocator> &allocator) {
    dy_ = MakeTensor(item.dtype, item.length, allocator);
    mask_ = MakeTensor(item.mask_dtype, item.mask_length, allocator);
    dx_ = MakeTensor(item.dtype, item.length, allocator);
    if (dy_ != nullptr && mask_ != nullptr) {
      FillGradient(dy_);
      FillMask(mask_, item.mask_cycle);
    }
  }

  bool AreUsable() const { return dy_ != nullptr && mask_ != nullptr && dx_ != nullptr; }

  std::vector<lite::Tensor *> Inputs(size_t count) const {
    std::vector<lite::Tensor *> all = {dy_, mask_};
    all.resize(count);
    return all;
  }

  std::vector<lite::Tensor *> Outputs() const { return {dx_}; }

  void ClearOutput() const { FillWithStaleBytes(dx_); }

  void Release() const {
    delete dy_;
    delete mask_;
    delete dx_;
  }

  const lite::Tensor *dy() const { return dy_; }
  const lite::Tensor *mask() const { return mask_; }
  const lite::Tensor *dx() const { return dx_; }

 private:
  lite::Tensor *dy_{nullptr};
  lite::Tensor *mask_{nullptr};
  lite::Tensor *dx_{nullptr};
};

void RunDropoutGradCase(const GradCase &item, const std::shared_ptr<DSPAllocator> &allocator) {
  GradTensors tensors(item, allocator);
  ASSERT_TRUE(tensors.AreUsable());
  tensors.ClearOutput();
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeParameter(item.ratio);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel(tensors.Inputs(kBothInputs), tensors.Outputs(), item.dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  // The factor comes from the case rather than from the ratio: recomputing it here with the expression the
  // kernel uses would make the reference agree with the implementation whatever that expression does, including
  // a scaling that went the wrong way.
  const float scale = item.scale;
  const auto dy_values = FloatValues(tensors.dy());
  const auto mask_values = FloatValues(tensors.mask());
  std::vector<float> expected(dy_values.size());
  std::transform(dy_values.begin(), dy_values.end(), mask_values.begin(), expected.begin(),
                 [scale](float value, float keep) { return value * keep * scale; });

  const auto got = FloatValues(tensors.dx());
  const int bad = FirstMismatch(got, expected, item.tolerance);
  ASSERT_LT(bad, 0) << "dx element " << bad << ": DSP " << got[bad] << " against the reference " << expected[bad];

  delete kernel;
  delete ctx;
  tensors.Release();
}

// The registry answer for a graph whose input count was trimmed, told as a bool so the caller owns the
// cleanup; ASSERT_* has nothing to return from here.
bool GradKernelIsRejected(const GradCase &item, size_t input_count, const std::shared_ptr<DSPAllocator> &allocator) {
  GradTensors tensors(item, allocator);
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
  auto *kernel = CreateKernel(tensors.Inputs(input_count), tensors.Outputs(), item.dtype, param, ctx);
  const bool refused = kernel == nullptr;
  delete kernel;
  delete ctx;
  tensors.Release();
  return refused;
}

GradCase MakeCase(TypeId dtype, float ratio, float scale, int mask_cycle, float tolerance) {
  return GradCase{dtype, kLength, ratio, scale, mask_cycle, tolerance, dtype, kLength};
}

// A graph whose mask is not the gradient's twin. The kernel reads the mask in the element width of the gradient
// and walks the three buffers with one length, so both of those differences have to be turned down before the
// device is handed anything.
GradCase MakeMaskApartCase(TypeId dtype, TypeId mask_dtype, int mask_length) {
  return GradCase{dtype, kLength, kHalfKeepProb, kHalfScale, kMaskCycle, kFp32ErrBound, mask_dtype, mask_length};
}
}  // namespace

TEST_F(TestDSP_DropoutGrad, Fp32_MaskedGradient) {
  // Half the elements survived the forward pass and were scaled by two, so their gradient comes back the
  // same way and the rest is zero.
  InitDSPRuntime();
  RunDropoutGradCase(MakeCase(kNumberTypeFloat32, kHalfKeepProb, kHalfScale, kMaskCycle, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DropoutGrad, Fp16_MaskedGradient) {
  InitDSPRuntime();
  RunDropoutGradCase(MakeCase(kNumberTypeFloat16, kHalfKeepProb, kHalfScale, kMaskCycle, kFp16ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DropoutGrad, Fp32_KeepsEverything) {
  // keep_prob of one with a full mask is the evaluation form: the gradient passes through unchanged.
  InitDSPRuntime();
  RunDropoutGradCase(MakeCase(kNumberTypeFloat32, kUnitKeepProb, kUnitScale, 1, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DropoutGrad, RejectsMissingMask) {
  // Without the mask there is nothing to tell which elements the forward pass dropped.
  InitDSPRuntime();
  ASSERT_TRUE(GradKernelIsRejected(MakeCase(kNumberTypeFloat32, kHalfKeepProb, kHalfScale, kMaskCycle, kFp32ErrBound),
                                   kSingleInput, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_DropoutGrad, RejectsRatioOutOfRange) {
  // A keep_prob above one scales the gradient up by a factor no forward pass could have produced.
  InitDSPRuntime();
  ASSERT_TRUE(GradKernelIsRejected(
    MakeCase(kNumberTypeFloat32, kOutOfRangeKeepProb, kHalfScale, kMaskCycle, kFp32ErrBound), kBothInputs, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_DropoutGrad, RejectsShorterMask) {
  // The device walks the three buffers with one length, so a mask that stops early would leave the tail of the
  // gradient untouched and read past what the forward pass wrote.
  InitDSPRuntime();
  ASSERT_TRUE(GradKernelIsRejected(MakeMaskApartCase(kNumberTypeFloat32, kNumberTypeFloat32, kShortMaskLength),
                                   kBothInputs, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_DropoutGrad, RejectsMaskOfAnotherType) {
  // The mask is read in the element width of the gradient, so an integer mask next to a float gradient would
  // have the device step over the values twice as far apart as they are.
  InitDSPRuntime();
  ASSERT_TRUE(
    GradKernelIsRejected(MakeMaskApartCase(kNumberTypeFloat32, kMaskAsIntegers, kLength), kBothInputs, allocator_));
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif
