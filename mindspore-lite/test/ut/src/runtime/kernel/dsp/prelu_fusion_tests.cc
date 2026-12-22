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

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/prelu_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-2f;
// The input walks a quarter step through a period of twenty-five around zero, covering the identity branch,
// the scaled branch and the element where the two meet.
constexpr int kLength = 512;
constexpr int kValueCycle = 25;
constexpr int kValueMiddle = 12;
constexpr float kValueStep = 0.25f;
constexpr float kDefaultSlope = 0.25f;
constexpr float kNegativeSlope = -0.5f;
constexpr float kZeroSlope = 0.0f;
constexpr float kInvalidSlope = std::numeric_limits<float>::infinity();
// A finite non-zero byte pattern, so an output the kernel forgot to write cannot look like a zero result.
constexpr int kStaleFillByte = 0x3c;

struct PReLUCase {
  TypeId dtype{kNumberTypeFloat32};
  float slope{kDefaultSlope};
  int slope_count{1};
  TypeId slope_dtype{kTypeUnknown};
  TypeId output_dtype{kTypeUnknown};
  std::vector<int> output_shape{kLength};
};

lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape, const std::shared_ptr<DSPAllocator> &allocator,
                         int64_t elements) {
  auto *tensor = new (std::nothrow) lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  tensor->set_allocator(allocator);
  if (elements > 0 && (tensor->MallocData(allocator) != lite::RET_OK || tensor->MutableData() == nullptr)) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

PReluParameter *CreateParam() {
  auto *param = static_cast<PReluParameter *>(malloc(sizeof(PReluParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(PReluParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_PReLUFusion;
  param->channel_shared_ = true;
  return param;
}

kernel::KernelKey PReLUKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PReLUFusion};
}

void StoreValues(TypeId dtype, void *data, const std::vector<float> &values) {
  for (size_t i = 0; i < values.size(); ++i) {
    if (dtype == kNumberTypeFloat16) {
      reinterpret_cast<uint16_t *>(data)[i] = Fp32ToFp16(values[i]);
    } else {
      reinterpret_cast<float *>(data)[i] = values[i];
    }
  }
}

float LoadValue(TypeId dtype, const void *data, size_t i) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[i]);
  }
  return reinterpret_cast<const float *>(data)[i];
}

void FillInput(TypeId dtype, void *data, int64_t count) {
  std::vector<float> values(static_cast<size_t>(count));
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = (static_cast<float>(static_cast<int>(i % kValueCycle) - kValueMiddle)) * kValueStep;
  }
  StoreValues(dtype, data, values);
}

int ElementsOf(const std::vector<int> &shape) {
  int count = 1;
  for (const int dim : shape) {
    count *= dim;
  }
  return count;
}

TypeId SlopeDtype(const PReLUCase &tc) { return tc.slope_dtype == kTypeUnknown ? tc.dtype : tc.slope_dtype; }

TypeId OutputDtype(const PReLUCase &tc) { return tc.output_dtype == kTypeUnknown ? tc.dtype : tc.output_dtype; }

void ReleaseRun(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_PReLUFusion : public DSPCommonTest {
 public:
  void RunCase(const PReLUCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *input = MakeTensor(tc.dtype, {kLength}, allocator_, kLength);
    ASSERT_NE(input, nullptr);
    FillInput(tc.dtype, input->MutableData(), input->ElementsNum());
    auto *slope = MakeTensor(SlopeDtype(tc), {tc.slope_count}, allocator_, tc.slope_count);
    ASSERT_NE(slope, nullptr);
    StoreValues(SlopeDtype(tc), slope->MutableData(),
                std::vector<float>(static_cast<size_t>(tc.slope_count), tc.slope));
    auto *output = MakeTensor(OutputDtype(tc), tc.output_shape, allocator_, ElementsOf(tc.output_shape));
    ASSERT_NE(output, nullptr);
    std::memset(output->MutableData(), kStaleFillByte, static_cast<size_t>(output->Size()));

    const kernel::KernelKey key = PReLUKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, slope}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifyOutput(tc, input, output);
    ReleaseRun(kernel, {input, slope, output}, ctx);
    UninitDSPRuntime();
  }

  // No kernel is registered for the dtype, so the operator stays on the CPU.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    const kernel::KernelKey key = PReLUKernelKey(dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);
    UninitDSPRuntime();
  }

  // Rejected at creation for constraints the kernel can check without slope data.
  void ExpectCreateRejected(const PReLUCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *input = MakeTensor(tc.dtype, {kLength}, allocator_, kLength);
    auto *slope = MakeTensor(SlopeDtype(tc), {tc.slope_count}, allocator_, tc.slope_count);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(slope, nullptr);
    StoreValues(SlopeDtype(tc), slope->MutableData(),
                std::vector<float>(static_cast<size_t>(tc.slope_count), tc.slope));
    auto *output = MakeTensor(OutputDtype(tc), tc.output_shape, allocator_, ElementsOf(tc.output_shape));
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = PReLUKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, slope}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseRun(kernel, {input, slope, output}, ctx);
    UninitDSPRuntime();
  }

 private:
  void VerifyOutput(const PReLUCase &tc, const lite::Tensor *input, const lite::Tensor *output) const {
    const float err = tc.dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
    for (int64_t i = 0; i < input->ElementsNum(); ++i) {
      const float x = LoadValue(tc.dtype, input->data(), static_cast<size_t>(i));
      const float expected = x > 0.0f ? x : x * tc.slope;
      const float actual = LoadValue(OutputDtype(tc), output->data(), static_cast<size_t>(i));
      EXPECT_NEAR(actual, expected, err) << "output[" << i << "]";
    }
  }
};

TEST_F(TestDSP_PReLUFusion, Fp32) { RunCase(PReLUCase()); }

TEST_F(TestDSP_PReLUFusion, Fp16) {
  PReLUCase tc;
  tc.dtype = kNumberTypeFloat16;
  RunCase(tc);
}

TEST_F(TestDSP_PReLUFusion, Fp32NegativeSlope) {
  PReLUCase tc;
  tc.slope = kNegativeSlope;
  RunCase(tc);
}

TEST_F(TestDSP_PReLUFusion, Fp32ZeroSlope) {
  PReLUCase tc;
  tc.slope = kZeroSlope;
  RunCase(tc);
}

TEST_F(TestDSP_PReLUFusion, NonFiniteSlopeRejected) {
  PReLUCase tc;
  tc.slope = kInvalidSlope;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_PReLUFusion, MultiSlopeRejected) {
  PReLUCase tc;
  tc.slope_count = 2;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_PReLUFusion, SlopeDtypeMismatchRejected) {
  PReLUCase tc;
  tc.slope_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_PReLUFusion, OutputDtypeMismatchRejected) {
  PReLUCase tc;
  tc.output_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_PReLUFusion, OutputShapeMismatchRejected) {
  PReLUCase tc;
  tc.output_shape = {kLength / 2};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_PReLUFusion, UnsupportedDtypeRejected) {
  // No creator is registered for int32, so the operator stays on the CPU.
  PReLUCase tc;
  tc.dtype = kNumberTypeInt32;
  ExpectNoKernel(tc.dtype);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
