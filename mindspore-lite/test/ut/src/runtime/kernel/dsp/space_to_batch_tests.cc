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
#include "src/litert/kernel/cpu/nnacl_c/fp32/space_to_batch_fp32.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// Two spatial axes blocked by two, so every output batch reads from a different corner of the input.
constexpr int kBatch = 1;
constexpr int kHeight = 8;
constexpr int kWidth = 8;
constexpr int kChannel = 4;
constexpr int kBlockH = 2;
constexpr int kBlockW = 2;
// A one-wide frame of zeros on the H axis, so the padded path is taken as well.
constexpr int kPadTop = 1;
constexpr int kPadBottom = 1;
constexpr int kPadLeft = 0;
constexpr int kPadRight = 0;
constexpr int kNoPad = 0;
constexpr int kBlockedAxes = 2;
constexpr int kPaddingValues = kBlockedAxes * 2;
constexpr int kInputCount = kBatch * kHeight * kWidth * kChannel;
constexpr int kOutBatch = kBatch * kBlockH * kBlockW;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;

// The generated values are quarters, which every dtype in the registration list carries exactly.
float InputValue(int index) { return static_cast<float>(index) * 0.25f - 4.0f; }

// Integer storage truncates the generated value, so the reference compares the stored value instead.
float StoredValue(TypeId dtype, int index) {
  if (dtype == kNumberTypeInt32) {
    return static_cast<float>(static_cast<int32_t>(InputValue(index)));
  }
  if (dtype == kNumberTypeInt16) {
    return static_cast<float>(static_cast<int16_t>(InputValue(index)));
  }
  return InputValue(index);
}

// A complex64 element carries a real and an imaginary part; the cases here keep the imaginary part zero.
constexpr int kComplexComponents = 2;

void StoreValue(lite::Tensor *tensor, int index, TypeId dtype, float value) {
  switch (dtype) {
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
      return;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
      return;
    case kNumberTypeComplex64: {
      auto *data = reinterpret_cast<float *>(tensor->MutableData());
      data[index * kComplexComponents] = value;
      data[index * kComplexComponents + 1] = 0.0f;
      return;
    }
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
      return;
    default:
      ADD_FAILURE() << "SpaceToBatch test does not carry dtype " << static_cast<int>(dtype) << ".";
      return;
  }
}

float LoadValue(const lite::Tensor *tensor, int index, TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat32:
      return reinterpret_cast<const float *>(tensor->data())[index];
    case kNumberTypeInt32:
      return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
    case kNumberTypeInt16:
      return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    case kNumberTypeComplex64:
      return reinterpret_cast<const float *>(tensor->data())[index * kComplexComponents];
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
    default:
      ADD_FAILURE() << "SpaceToBatch test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}

// The padded NHWC reference the device implements: output batch b reads from the corner of the
// input named by (shift_h, shift_w), and padded positions stay zero.
std::vector<float> Reference(const std::vector<float> &input, const std::vector<int> &paddings) {
  const int out_h = (kHeight + paddings[0] + paddings[1]) / kBlockH;
  const int out_w = (kWidth + paddings[2] + paddings[3]) / kBlockW;
  std::vector<float> output(static_cast<size_t>(kOutBatch * out_h * out_w * kChannel), 0.0f);
  int out_index = 0;
  for (int out_b = 0; out_b < kOutBatch; ++out_b) {
    const int in_b = out_b % kBatch;
    const int shift_w = (out_b / kBatch) % kBlockW;
    const int shift_h = (out_b / kBatch) / kBlockW;
    for (int oh = 0; oh < out_h; ++oh) {
      for (int ow = 0; ow < out_w; ++ow) {
        const int in_h_pos = oh * kBlockH + shift_h - paddings[0];
        const int in_w_pos = ow * kBlockW + shift_w - paddings[2];
        for (int c = 0; c < kChannel; ++c) {
          if (in_h_pos >= 0 && in_h_pos < kHeight && in_w_pos >= 0 && in_w_pos < kWidth) {
            const int in_index = ((in_b * kHeight + in_h_pos) * kWidth + in_w_pos) * kChannel + c;
            output[static_cast<size_t>(out_index)] = input[static_cast<size_t>(in_index)];
          }
          ++out_index;
        }
      }
    }
  }
  return output;
}

std::vector<int> OutShape(const std::vector<int> &paddings) {
  return {kOutBatch, (kHeight + paddings[0] + paddings[1]) / kBlockH, (kWidth + paddings[2] + paddings[3]) / kBlockW,
          kChannel};
}
}  // namespace

class TestDSP_SpaceToBatch : public DSPCommonTest {
 public:
  // One pass with the block and paddings taken from the parameter.
  void RunCase(TypeId dtype, const std::vector<int> &paddings, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SpaceToBatchParameter *>(malloc(sizeof(SpaceToBatchParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SpaceToBatchParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SpaceToBatch;
    param->block_sizes_[0] = kBlockH;
    param->block_sizes_[1] = kBlockW;
    param->m_ = kBlockedAxes;
    for (int i = 0; i < kPaddingValues; ++i) {
      param->paddings_[i] = paddings[static_cast<size_t>(i)];
    }

    const std::vector<int> in_shape = {kBatch, kHeight, kWidth, kChannel};
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    std::vector<float> values(static_cast<size_t>(kInputCount));
    for (int i = 0; i < kInputCount; ++i) {
      const float stored = StoredValue(dtype, i);
      values[static_cast<size_t>(i)] = stored;
      StoreValue(input, i, dtype, stored);
    }
    inputs.push_back(input);

    const std::vector<int> out_shape = OutShape(paddings);
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SpaceToBatch};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = Reference(values, paddings);
    for (size_t i = 0; i < expected.size(); ++i) {
      const float got = LoadValue(output, static_cast<int>(i), dtype);
      ASSERT_LE(std::fabs(got - expected[i]), tolerance) << "space_to_batch differs at element " << i;
    }

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the block sizes live in the parameter.
  void ExpectRejected(const std::vector<int> &out_shape, int block_h, int block_w, int blocked_axes = kBlockedAxes) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SpaceToBatchParameter *>(malloc(sizeof(SpaceToBatchParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SpaceToBatchParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SpaceToBatch;
    param->block_sizes_[0] = block_h;
    param->block_sizes_[1] = block_w;
    param->m_ = blocked_axes;

    inputs.push_back(
      new lite::Tensor(kNumberTypeFloat32, {kBatch, kHeight, kWidth, kChannel}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SpaceToBatch};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete inputs[0];
    delete outputs[0];
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SpaceToBatch, Fp32) { RunCase(kNumberTypeFloat32, {kNoPad, kNoPad, kNoPad, kNoPad}, kFp32ErrBound); }

TEST_F(TestDSP_SpaceToBatch, Fp16) { RunCase(kNumberTypeFloat16, {kNoPad, kNoPad, kNoPad, kNoPad}, kFp16ErrBound); }

TEST_F(TestDSP_SpaceToBatch, Int32) { RunCase(kNumberTypeInt32, {kNoPad, kNoPad, kNoPad, kNoPad}, 0.0f); }

TEST_F(TestDSP_SpaceToBatch, Int16) { RunCase(kNumberTypeInt16, {kNoPad, kNoPad, kNoPad, kNoPad}, 0.0f); }

TEST_F(TestDSP_SpaceToBatch, Complex64) {
  RunCase(kNumberTypeComplex64, {kNoPad, kNoPad, kNoPad, kNoPad}, kFp32ErrBound);
}

// The padded axis stays zero where the input ends.
TEST_F(TestDSP_SpaceToBatch, Fp32Padded) {
  RunCase(kNumberTypeFloat32, {kPadTop, kPadBottom, kPadLeft, kPadRight}, kFp32ErrBound);
}

// A block the padded height is not divisible by names no output extent.
TEST_F(TestDSP_SpaceToBatch, IndivisibleBlockIsRejected) {
  ExpectRejected(OutShape({kNoPad, kNoPad, kNoPad, kNoPad}), kBlockH + 1, kBlockW);
}

// The output has to be the batched shape of the input.
TEST_F(TestDSP_SpaceToBatch, OutputShapeIsRejected) {
  auto out_shape = OutShape({kNoPad, kNoPad, kNoPad, kNoPad});
  out_shape[3] = out_shape[3] + 1;
  ExpectRejected(out_shape, kBlockH, kBlockW);
}

// A description that blocks one axis would be read one block short, so it is refused.
TEST_F(TestDSP_SpaceToBatch, BlockCountIsRejected) {
  ExpectRejected(OutShape({kNoPad, kNoPad, kNoPad, kNoPad}), kBlockH, kBlockW, kBlockedAxes - 1);
}

class TestDSP_SpaceToBatchND : public DSPCommonTest {
 public:
  // One pass with the block and paddings read from the operands.
  void RunCase(TypeId dtype, const std::vector<int> &paddings, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SpaceToBatchParameter *>(malloc(sizeof(SpaceToBatchParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SpaceToBatchParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SpaceToBatchND;

    const std::vector<int> in_shape = {kBatch, kHeight, kWidth, kChannel};
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    std::vector<float> values(static_cast<size_t>(kInputCount));
    for (int i = 0; i < kInputCount; ++i) {
      const float stored = StoredValue(dtype, i);
      values[static_cast<size_t>(i)] = stored;
      StoreValue(input, i, dtype, stored);
    }
    inputs.push_back(input);

    const std::vector<int32_t> block_values = {kBlockH, kBlockW};
    auto *block = new lite::Tensor(kNumberTypeInt32, {kBlockedAxes}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, block->MallocData(allocator_));
    std::memcpy(block->MutableData(), block_values.data(), sizeof(int32_t) * block_values.size());
    inputs.push_back(block);

    std::vector<int32_t> padding_values(kPaddingValues);
    for (int i = 0; i < kPaddingValues; ++i) {
      padding_values[static_cast<size_t>(i)] = paddings[static_cast<size_t>(i)];
    }
    auto *padding = new lite::Tensor(kNumberTypeInt32, {kPaddingValues}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, padding->MallocData(allocator_));
    std::memcpy(padding->MutableData(), padding_values.data(), sizeof(int32_t) * padding_values.size());
    inputs.push_back(padding);

    const std::vector<int> out_shape = OutShape(paddings);
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SpaceToBatchND};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = Reference(values, paddings);
    for (size_t i = 0; i < expected.size(); ++i) {
      const float got = LoadValue(output, static_cast<int>(i), dtype);
      ASSERT_LE(std::fabs(got - expected[i]), tolerance) << "space_to_batch_nd differs at element " << i;
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the operands carry one block per blocked axis and a pair of bounds each.
  void ExpectRejected(const std::vector<int> &padding_shape, const std::vector<int> &block_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SpaceToBatchParameter *>(malloc(sizeof(SpaceToBatchParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SpaceToBatchParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SpaceToBatchND;

    inputs.push_back(
      new lite::Tensor(kNumberTypeFloat32, {kBatch, kHeight, kWidth, kChannel}, NHWC, lite::Category::CONST_TENSOR));
    auto *block = new lite::Tensor(kNumberTypeInt32, block_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, block->MallocData(allocator_));
    std::vector<int32_t> block_values(static_cast<size_t>(block_shape[0]), kBlockH);
    if (block_values.size() > 1) {
      block_values[1] = kBlockW;
    }
    std::memcpy(block->MutableData(), block_values.data(), sizeof(int32_t) * block_values.size());
    inputs.push_back(block);
    auto *padding = new lite::Tensor(kNumberTypeInt32, padding_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, padding->MallocData(allocator_));
    std::vector<int32_t> padding_values(static_cast<size_t>(padding_shape[0]), kNoPad);
    std::memcpy(padding->MutableData(), padding_values.data(), sizeof(int32_t) * padding_values.size());
    inputs.push_back(padding);
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, OutShape({kNoPad, kNoPad, kNoPad, kNoPad}), NHWC,
                                       lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SpaceToBatchND};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete outputs[0];
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SpaceToBatchND, Fp32) { RunCase(kNumberTypeFloat32, {kNoPad, kNoPad, kNoPad, kNoPad}, kFp32ErrBound); }

TEST_F(TestDSP_SpaceToBatchND, Fp16Padded) {
  RunCase(kNumberTypeFloat16, {kPadTop, kPadBottom, kPadLeft, kPadRight}, kFp16ErrBound);
}

TEST_F(TestDSP_SpaceToBatchND, Int16) { RunCase(kNumberTypeInt16, {kNoPad, kNoPad, kNoPad, kNoPad}, 0.0f); }

TEST_F(TestDSP_SpaceToBatchND, Complex64) {
  RunCase(kNumberTypeComplex64, {kNoPad, kNoPad, kNoPad, kNoPad}, kFp32ErrBound);
}

// One padding per blocked axis means two pairs, so a three-value operand names nothing.
TEST_F(TestDSP_SpaceToBatchND, PaddingCountIsRejected) { ExpectRejected({kPaddingValues - 1}, {kBlockedAxes}); }

// The device reads the H and W blocks, so a single-block operand is refused rather than read short.
TEST_F(TestDSP_SpaceToBatchND, BlockCountIsRejected) { ExpectRejected({kPaddingValues}, {kBlockedAxes - 1}); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
