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
#include "src/litert/kernel/cpu/nnacl_c/space_to_depth_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kBatch = 2;
constexpr int kHeight = 4;
constexpr int kWidth = 4;
constexpr int kChannel = 3;
constexpr int kBlock = 2;
constexpr int kOutHeight = kHeight / kBlock;
constexpr int kOutWidth = kWidth / kBlock;
constexpr int kOutChannel = kChannel * kBlock * kBlock;
constexpr int kInputCount = kBatch * kHeight * kWidth * kChannel;
constexpr int kOutputCount = kBatch * kOutHeight * kOutWidth * kOutChannel;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;

// Integer values are carried by every dtype in the FT04 list without rounding.
float InputValue(int index) { return static_cast<float>(index % 23 - 11); }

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
      ADD_FAILURE() << "SpaceToDepth test does not carry dtype " << static_cast<int>(dtype) << ".";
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
      ADD_FAILURE() << "SpaceToDepth test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}

// The block of B x B spatial positions moves into the channel axis: out[n, h, w, (kh*B + kw)*C + c] is
// in[n, h*B + kh, w*B + kw, c].
std::vector<float> Reference(const std::vector<float> &input) {
  std::vector<float> output(static_cast<size_t>(kOutputCount));
  for (int n = 0; n < kBatch; ++n) {
    for (int h = 0; h < kOutHeight; ++h) {
      for (int w = 0; w < kOutWidth; ++w) {
        for (int c = 0; c < kChannel; ++c) {
          for (int k_h = 0; k_h < kBlock; ++k_h) {
            for (int k_w = 0; k_w < kBlock; ++k_w) {
              const int y_in = h * kBlock + k_h;
              const int x_in = w * kBlock + k_w;
              const int c_out = (k_h * kBlock + k_w) * kChannel + c;
              const int in_index = ((n * kHeight + y_in) * kWidth + x_in) * kChannel + c;
              const int out_index = ((n * kOutHeight + h) * kOutWidth + w) * kOutChannel + c_out;
              output[static_cast<size_t>(out_index)] = input[static_cast<size_t>(in_index)];
            }
          }
        }
      }
    }
  }
  return output;
}
}  // namespace

class TestDSP_SpaceToDepth : public DSPCommonTest {
 public:
  // One pass with the block size taken from the parameter.
  void RunCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SpaceToDepthParameter *>(malloc(sizeof(SpaceToDepthParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SpaceToDepthParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SpaceToDepth;
    param->block_size_ = kBlock;

    const std::vector<int> in_shape = {kBatch, kHeight, kWidth, kChannel};
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    std::vector<float> values(static_cast<size_t>(kInputCount));
    for (int i = 0; i < kInputCount; ++i) {
      values[static_cast<size_t>(i)] = InputValue(i);
      StoreValue(input, i, dtype, InputValue(i));
    }
    inputs.push_back(input);

    const std::vector<int> out_shape = {kBatch, kOutHeight, kOutWidth, kOutChannel};
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SpaceToDepth};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = Reference(values);
    for (int i = 0; i < kOutputCount; ++i) {
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected[static_cast<size_t>(i)]), tolerance)
        << "space_to_depth differs at element " << i;
    }

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the parameter carries the block size.
  void ExpectRejected(const std::vector<int> &out_shape, int block) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = static_cast<SpaceToDepthParameter *>(malloc(sizeof(SpaceToDepthParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SpaceToDepthParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_SpaceToDepth;
    param->block_size_ = block;

    inputs.push_back(
      new lite::Tensor(kNumberTypeFloat32, {kBatch, kHeight, kWidth, kChannel}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SpaceToDepth};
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

TEST_F(TestDSP_SpaceToDepth, Fp32) { RunCase(kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_SpaceToDepth, Fp16) { RunCase(kNumberTypeFloat16, kFp16ErrBound); }
TEST_F(TestDSP_SpaceToDepth, Int32) { RunCase(kNumberTypeInt32, 0.0f); }
TEST_F(TestDSP_SpaceToDepth, Int16) { RunCase(kNumberTypeInt16, 0.0f); }
TEST_F(TestDSP_SpaceToDepth, Complex64) { RunCase(kNumberTypeComplex64, kFp32ErrBound); }
// The output carries a block of B x B channel groups, so a channel count without one is refused.
TEST_F(TestDSP_SpaceToDepth, OutputShapeIsRejected) {
  ExpectRejected({kBatch, kOutHeight, kOutWidth, kChannel}, kBlock);
}
// A spatial extent the block does not divide names no output extent.
TEST_F(TestDSP_SpaceToDepth, BlockNotDividingIsRejected) {
  ExpectRejected({kBatch, kOutHeight, kOutWidth, kOutChannel}, kBlock + 1);
}
// A block size of zero would divide in the geometry, so it is refused before that division.
TEST_F(TestDSP_SpaceToDepth, BlockSizeNotPositiveIsRejected) {
  ExpectRejected({kBatch, kOutHeight, kOutWidth, kOutChannel}, 0);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
