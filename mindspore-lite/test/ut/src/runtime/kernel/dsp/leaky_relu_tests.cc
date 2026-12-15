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
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/activation_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-2f;
// The input walks a quarter step through a period of twenty-five around zero, so it covers the identity branch,
// the scaled branch and the point where the two meet.
constexpr int kLength = 512;
constexpr int kValueCycle = 25;
constexpr int kValueMiddle = 12;
constexpr float kValueStep = 0.25f;
constexpr float kDefaultAlpha = 0.01f;
constexpr float kScaledAlpha = 0.5f;
constexpr float kInvalidAlpha = std::numeric_limits<float>::infinity();
constexpr float kNotANumberAlpha = std::numeric_limits<float>::quiet_NaN();
// A finite non-zero byte pattern, so an output the kernel forgot to clear cannot look like a zero.
constexpr int kStaleFillByte = 0x3c;
// The answer of the element scan when no element disagrees.
constexpr int kNoMismatch = -1;

struct LeakyReluCase {
  TypeId dtype;
  int length;
  float alpha;
  int activation_type;
  float tolerance;
};

class TestDSP_LeakyRelu : public DSPCommonTest {};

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

void FillWithStaleBytes(lite::Tensor *tensor) {
  std::memset(tensor->MutableData(), kStaleFillByte,
              static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(tensor->data_type()));
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc rather
// than new. The leaky unit travels in the parameter the activation family shares, whose subtype field names the
// expression and whose alpha attribute reaches the negative branch, which is what the populate function writes
// here. The primitive type is a separate knob: the kernel under test is looked up by the one it registered itself
// on, and the Activation key is checked against the family's own kernel.
ActivationParameter *MakeParameter(float alpha, int activation_type,
                                   int primitive_type = static_cast<int>(schema::PrimitiveType_LeakyRelu)) {
  auto *param = static_cast<ActivationParameter *>(malloc(sizeof(ActivationParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(ActivationParameter));
  param->op_parameter_.type_ = primitive_type;
  param->type_ = activation_type;
  param->alpha_ = alpha;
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
// agrees. A difference that is itself a non-number counts as a disagreement, which is what the negated form of the
// comparison says: an element the device wrote as a non-number would never answer true to a plain "larger than the
// tolerance", and the case would pass on a buffer full of them.
int FirstMismatch(const std::vector<float> &got, const std::vector<float> &expected, float tolerance) {
  std::vector<float> error(expected.size());
  std::transform(got.begin(), got.end(), expected.begin(), error.begin(),
                 [](float value, float want) { return std::fabs(value - want); });
  const auto bad = std::find_if(error.begin(), error.end(), [tolerance](float value) { return !(value <= tolerance); });
  return bad == error.end() ? kNoMismatch : static_cast<int>(bad - error.begin());
}

// Returns the kernel for the key, or nullptr when the key is unknown or the creator refuses it. Once the creator
// is invoked it takes the parameter over (LiteKernel::~LiteKernel frees it even when CheckSpecs then rejects the
// kernel), so *param is cleared whenever the creator ran; the caller still owns the parameter only on a registry
// miss. That keeps both the double free and the miss leak out of the callers.
kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype, ActivationParameter **param, lite::InnerContext *ctx,
                                 int primitive_type = static_cast<int>(schema::PrimitiveType_LeakyRelu)) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, primitive_type};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    return nullptr;
  }
  auto *raw = reinterpret_cast<OpParameter *>(*param);
  *param = nullptr;
  return creator(inputs, outputs, raw, ctx, key);
}

void RunLeakyReluCase(const LeakyReluCase &item, const std::shared_ptr<DSPAllocator> &allocator) {
  auto *input = MakeTensor(item.dtype, item.length, allocator);
  auto *output = MakeTensor(item.dtype, item.length, allocator);
  ASSERT_TRUE(input != nullptr && output != nullptr);
  FillInput(input);
  FillWithStaleBytes(output);
  const std::vector<lite::Tensor *> inputs = {input};
  const std::vector<lite::Tensor *> outputs = {output};

  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeParameter(item.alpha, item.activation_type);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel(inputs, outputs, item.dtype, &param, ctx);
  ASSERT_NE(kernel, nullptr);
  // The reference is drawn from the input as it stands before the device touches anything: reading it after the
  // run would let a kernel that writes into the input buffer agree with itself.
  const auto in_values = FloatValues(input);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected(in_values.size());
  std::transform(in_values.begin(), in_values.end(), expected.begin(),
                 [item](float value) { return value >= 0 ? value : item.alpha * value; });

  const auto got = FloatValues(output);
  const int bad = FirstMismatch(got, expected, item.tolerance);
  ASSERT_LT(bad, 0) << "output element " << bad << ": DSP " << got[bad] << " against the reference " << expected[bad];

  delete kernel;
  delete ctx;
  delete input;
  delete output;
}

// The registry answer for a graph the kernel should refuse, told as a bool so the caller owns the cleanup;
// ASSERT_* has nothing to return from here.
bool LeakyReluKernelIsRejected(const LeakyReluCase &item, const std::shared_ptr<DSPAllocator> &allocator) {
  auto *input = MakeTensor(item.dtype, item.length, allocator);
  auto *output = MakeTensor(item.dtype, item.length, allocator);
  if (input == nullptr || output == nullptr) {
    delete input;
    delete output;
    return false;
  }
  FillInput(input);
  const std::vector<lite::Tensor *> inputs = {input};
  const std::vector<lite::Tensor *> outputs = {output};
  auto *ctx = new lite::InnerContext;
  auto *param = MakeParameter(item.alpha, item.activation_type);
  if (ctx->Init() != lite::RET_OK || param == nullptr) {
    delete ctx;
    free(param);
    delete input;
    delete output;
    return false;
  }
  auto *kernel = CreateKernel(inputs, outputs, item.dtype, &param, ctx);
  const bool refused = kernel == nullptr;
  free(param);  // non-null only on a registry miss; the creator clears it otherwise
  delete kernel;
  delete ctx;
  delete input;
  delete output;
  return refused;
}

// The registry keeps only the last creator it is handed for a key, so a kernel registered on the Activation key
// would take the whole family away from the one that walks it by subtype. Nothing inside this file's own cases can
// show that, because none of them ask for that key; the answer a plain ReLU node gets is what says the family is
// still served. No device call settles it either way: the registry lookup and the kernel's own checks do.
bool ActivationFamilyStillServed(const std::shared_ptr<DSPAllocator> &allocator) {
  auto *input = MakeTensor(kNumberTypeFloat32, kLength, allocator);
  auto *output = MakeTensor(kNumberTypeFloat32, kLength, allocator);
  if (input == nullptr || output == nullptr) {
    delete input;
    delete output;
    return false;
  }
  FillInput(input);
  const std::vector<lite::Tensor *> inputs = {input};
  const std::vector<lite::Tensor *> outputs = {output};
  auto *ctx = new lite::InnerContext;
  auto *param = MakeParameter(kDefaultAlpha, static_cast<int>(schema::ActivationType_RELU),
                              static_cast<int>(schema::PrimitiveType_Activation));
  kernel::LiteKernel *kernel = nullptr;
  if (ctx->Init() == lite::RET_OK && param != nullptr) {
    kernel = CreateKernel(inputs, outputs, kNumberTypeFloat32, &param, ctx,
                          static_cast<int>(schema::PrimitiveType_Activation));
  }
  const bool served = kernel != nullptr;
  free(param);  // non-null only when the creator was never reached (init failed or registry miss)
  delete kernel;
  delete ctx;
  delete input;
  delete output;
  return served;
}

LeakyReluCase MakeCase(TypeId dtype, float alpha, float tolerance) {
  return LeakyReluCase{dtype, kLength, alpha, static_cast<int>(schema::ActivationType_LEAKY_RELU), tolerance};
}
}  // namespace

TEST_F(TestDSP_LeakyRelu, Fp32_DefaultAlpha) {
  // The positive half passes through and the negative half is scaled by the small default slope.
  InitDSPRuntime();
  RunLeakyReluCase(MakeCase(kNumberTypeFloat32, kDefaultAlpha, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_LeakyRelu, Fp16_DefaultAlpha) {
  InitDSPRuntime();
  RunLeakyReluCase(MakeCase(kNumberTypeFloat16, kDefaultAlpha, kFp16ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_LeakyRelu, Fp32_ScaledNegativeBranch) {
  // A slope of one half leaves the positive branch alone and halves every negative element.
  InitDSPRuntime();
  RunLeakyReluCase(MakeCase(kNumberTypeFloat32, kScaledAlpha, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_LeakyRelu, RejectsOtherActivationSubtype) {
  // The parameter this kernel reads is the one the activation family shares, so a node that names another
  // expression under it has to be refused rather than answered with the leaky unit.
  InitDSPRuntime();
  auto item = MakeCase(kNumberTypeFloat32, kDefaultAlpha, kFp32ErrBound);
  item.activation_type = static_cast<int>(schema::ActivationType_RELU);
  ASSERT_TRUE(LeakyReluKernelIsRejected(item, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_LeakyRelu, LeavesTheActivationFamilyToItsOwnKernel) {
  // The registration that claimed the Activation key would make every other activation impossible to build on the
  // device, and a run filtered down to one operator cannot see that at all.
  InitDSPRuntime();
  ASSERT_TRUE(ActivationFamilyStillServed(allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_LeakyRelu, RejectsAlphaWithoutNumber) {
  // An infinite slope poisons the whole negative branch, which no shape check could show.
  InitDSPRuntime();
  auto item = MakeCase(kNumberTypeFloat32, kInvalidAlpha, kFp32ErrBound);
  ASSERT_TRUE(LeakyReluKernelIsRejected(item, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_LeakyRelu, RejectsAlphaThatIsNotANumber) {
  // Every plain comparison with a non-number answers false, so a slope like this slips through a range test alone
  // and would hand the device a branch that computes nothing.
  InitDSPRuntime();
  auto item = MakeCase(kNumberTypeFloat32, kNotANumberAlpha, kFp32ErrBound);
  ASSERT_TRUE(LeakyReluKernelIsRejected(item, allocator_));
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif
