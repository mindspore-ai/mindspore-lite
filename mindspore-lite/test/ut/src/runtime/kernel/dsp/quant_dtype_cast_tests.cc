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
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kLength = 128;
// The scale is a power of two and the operands move in exact steps of it, so the quotient the device rounds is an
// integer and the expected byte does not depend on which way a half-way value would be rounded. The step count is
// wide enough that the quotient leaves the int8 range on both sides, which is what exercises the saturation: with
// zp=-3 the values span [-40, 40] and the quotients span [-163, 157].
constexpr double kScale = 0.25;
constexpr int32_t kZeroPoint = -3;
constexpr int kValueMod = 17;
constexpr int kValueCenter = kValueMod / 2;
constexpr int kValueSteps = 20;
constexpr size_t kPerTensorParams = 1;
constexpr int32_t kOutOfRangeZeroPoint = 1000;
constexpr int64_t kInt8Min = -128;
constexpr int64_t kInt8Max = 127;
// The parameters the fallback case hangs on the input side, and the never-initialised slot it hangs on the output.
constexpr double kInputSideScale = 0.5;
constexpr int32_t kInputSideZeroPoint = 1;

double ValueOf(size_t i) {
  const int step = static_cast<int>(i % kValueMod) - kValueCenter;
  return static_cast<double>(step * kValueSteps) * kScale;
}

int8_t Quantize(double value, double scale, int32_t zero_point) {
  const int64_t rounded = static_cast<int64_t>(std::lround(value / scale + static_cast<double>(zero_point)));
  const int64_t clamped = std::min<int64_t>(std::max<int64_t>(rounded, kInt8Min), kInt8Max);
  return static_cast<int8_t>(clamped);
}

int8_t QuantizedValueOf(size_t i) { return Quantize(ValueOf(i), kScale, kZeroPoint); }

void StoreInput(void *buf, size_t i, TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(ValueOf(i));
      break;
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(ValueOf(i)));
      break;
    default:
      ADD_FAILURE() << "quant_dtype_cast test: no value was stored for dtype " << static_cast<int>(dtype) << ".";
      break;
  }
}
}  // namespace

class TestDSP_QuantDTypeCast : public DSPCommonTest {
 public:
  // One quantization: a real tensor and the int8 tensor its parameters describe.
  void RunQuantizeCase(TypeId src_dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<QuantDTypeCastParameter *>(malloc(sizeof(QuantDTypeCastParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(QuantDTypeCastParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_QuantDTypeCast;
    param->srcT = static_cast<int32_t>(src_dtype);
    param->dstT = static_cast<int32_t>(kNumberTypeInt8);

    auto *input = new lite::Tensor(src_dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    for (int i = 0; i < kLength; ++i) {
      StoreInput(input->MutableData(), static_cast<size_t>(i), src_dtype);
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(kNumberTypeInt8, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, static_cast<size_t>(kLength) * lite::DataTypeSize(kNumberTypeInt8));
    output->AddQuantParam(MakeQuantParam(kScale, kZeroPoint));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, src_dtype, NHWC, schema::PrimitiveType_QuantDTypeCast};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *got = reinterpret_cast<const int8_t *>(output->data());
    for (int i = 0; i < kLength; ++i) {
      ASSERT_EQ(got[i], QuantizedValueOf(static_cast<size_t>(i)))
        << "quant_dtype_cast differs at element " << i << " (input " << ValueOf(static_cast<size_t>(i)) << ")";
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

  // An output tensor whose quant parameter was never initialised is not a scale: the CPU kernel falls back to the
  // input tensor's parameters, and this kernel keeps the same rule so both paths pick the same numbers.
  void RunInputParamFallbackCase() {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<QuantDTypeCastParameter *>(malloc(sizeof(QuantDTypeCastParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(QuantDTypeCastParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_QuantDTypeCast;
    param->srcT = static_cast<int32_t>(kNumberTypeFloat32);
    param->dstT = static_cast<int32_t>(kNumberTypeInt8);

    auto *input = new lite::Tensor(kNumberTypeFloat32, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    for (int i = 0; i < kLength; ++i) {
      StoreInput(input->MutableData(), static_cast<size_t>(i), kNumberTypeFloat32);
    }
    input->AddQuantParam(MakeQuantParam(kInputSideScale, kInputSideZeroPoint));
    inputs.push_back(input);

    auto *output = new lite::Tensor(kNumberTypeInt8, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, static_cast<size_t>(kLength) * lite::DataTypeSize(kNumberTypeInt8));
    output->AddQuantParam(MakeQuantParam(kScale, kZeroPoint, false));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_QuantDTypeCast};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *got = reinterpret_cast<const int8_t *>(output->data());
    for (int i = 0; i < kLength; ++i) {
      ASSERT_EQ(got[i], Quantize(ValueOf(static_cast<size_t>(i)), kInputSideScale, kInputSideZeroPoint))
        << "quant_dtype_cast differs at element " << i;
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

  // A key the registry holds nothing for: int8 on the way in is the FT78 direction, and FT04 has no such kernel.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_QuantDTypeCast};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description the kernel turns down.
  void ExpectRejected(TypeId src_dtype, TypeId dst_dtype, int32_t described_dst, int64_t out_length, size_t param_count,
                      double scale, int32_t zero_point) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(src_dtype, {kLength}, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dst_dtype, {static_cast<int>(out_length)}, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    for (size_t i = 0; i < param_count; ++i) {
      outputs.front()->AddQuantParam(MakeQuantParam(scale, zero_point));
    }
    auto *param = static_cast<QuantDTypeCastParameter *>(malloc(sizeof(QuantDTypeCastParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(QuantDTypeCastParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_QuantDTypeCast;
    param->srcT = static_cast<int32_t>(src_dtype);
    param->dstT = described_dst;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, src_dtype, NHWC, schema::PrimitiveType_QuantDTypeCast};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    EXPECT_EQ(creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key), nullptr);
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  static lite::LiteQuantParam MakeQuantParam(double scale, int32_t zero_point, bool inited = true) {
    lite::LiteQuantParam quant{};
    quant.scale = scale;
    quant.zeroPoint = zero_point;
    quant.inited = inited;
    return quant;
  }
};

TEST_F(TestDSP_QuantDTypeCast, Fp32) { RunQuantizeCase(kNumberTypeFloat32); }
TEST_F(TestDSP_QuantDTypeCast, Fp16) { RunQuantizeCase(kNumberTypeFloat16); }
// The output slot was never initialised, so the input side's parameters are what the cast uses, as on the CPU.
TEST_F(TestDSP_QuantDTypeCast, UninitialisedOutputParamUsesInputSide) { RunInputParamFallbackCase(); }

TEST_F(TestDSP_QuantDTypeCast, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
TEST_F(TestDSP_QuantDTypeCast, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
// Without a scale there is nothing to divide by, and the CPU kernel refuses the same way.
TEST_F(TestDSP_QuantDTypeCast, NoQuantParamsIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt8, static_cast<int32_t>(kNumberTypeInt8), kLength, 0, kScale,
                 kZeroPoint);
}
// The device reads one scale for the whole tensor; a per-channel list has no single number to hand it.
TEST_F(TestDSP_QuantDTypeCast, PerChannelQuantParamsIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt8, static_cast<int32_t>(kNumberTypeInt8), kLength,
                 kPerTensorParams + 1, kScale, kZeroPoint);
}
TEST_F(TestDSP_QuantDTypeCast, ScaleNotPositiveIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt8, static_cast<int32_t>(kNumberTypeInt8), kLength, kPerTensorParams,
                 0.0, kZeroPoint);
}
TEST_F(TestDSP_QuantDTypeCast, ZeroPointOutOfRangeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt8, static_cast<int32_t>(kNumberTypeInt8), kLength, kPerTensorParams,
                 kScale, kOutOfRangeZeroPoint);
}
TEST_F(TestDSP_QuantDTypeCast, DescribedDstDiffersIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt8, static_cast<int32_t>(kNumberTypeFloat32), kLength,
                 kPerTensorParams, kScale, kZeroPoint);
}
TEST_F(TestDSP_QuantDTypeCast, OutputElementsDifferIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt8, static_cast<int32_t>(kNumberTypeInt8), kLength / 2,
                 kPerTensorParams, kScale, kZeroPoint);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
