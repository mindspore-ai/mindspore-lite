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

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/batch_to_space_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
constexpr size_t kBlockHDim = 0;
constexpr size_t kBlockWDim = 1;
constexpr size_t kCropCount = 4;
constexpr size_t kCropTop = 0;
constexpr size_t kCropBottom = 1;
constexpr size_t kCropLeft = 2;
constexpr size_t kCropRight = 3;
using Crops = std::array<int, kCropCount>;  // top, bottom, left, right, the order of batch_to_space_parameter.h
constexpr int kBatch = 4;
constexpr int kHeight = 2;
constexpr int kWidth = 3;
constexpr int kChannel = 2;
constexpr int kBlockH = 2;
constexpr int kBlockW = 2;
constexpr int kOutBatch = kBatch / (kBlockH * kBlockW);
// A batch whose output holds more than one batch: only then does the mapping from output batch n to
// input batch n + out_batch * block_idx leave its n == 0 case.
constexpr int kBatchMulti = 2 * kBlockH * kBlockW;
constexpr Crops kNoCrops = {0, 0, 0, 0};
// Crops that are not a multiple of the block factors, so the first and the last output row and the
// last two output columns are dropped.
constexpr Crops kUnevenCrops = {1, 1, 1, 2};
// A different byte pattern per element: any wrong (batch, block, row, column) mapping reorders them.
constexpr uint8_t kByteSeed = 23;
constexpr uint8_t kByteStride = 53;
constexpr uint8_t kOutSentinel = 0x3C;

size_t InCount(int batch) { return static_cast<size_t>(batch) * kHeight * kWidth * kChannel; }

std::vector<int> OutShape(const Crops &crops, int batch) {
  return {batch / (kBlockH * kBlockW), kHeight * kBlockH - crops[kCropTop] - crops[kCropBottom],
          kWidth * kBlockW - crops[kCropLeft] - crops[kCropRight], kChannel};
}

BatchToSpaceParameter *CreateParam(const Crops &crops) {
  auto *param = reinterpret_cast<BatchToSpaceParameter *>(malloc(sizeof(BatchToSpaceParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(BatchToSpaceParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_BatchToSpaceND;
  param->block_shape_[kBlockHDim] = kBlockH;
  param->block_shape_[kBlockWDim] = kBlockW;
  for (size_t i = 0; i < crops.size(); ++i) {
    param->crops_[i] = crops[i];
  }
  return param;
}

void FillInput(void *buf, size_t elem_size, int batch) {
  auto *bytes = reinterpret_cast<uint8_t *>(buf);
  const size_t count = InCount(batch);
  for (size_t i = 0; i < count; ++i) {
    for (size_t b = 0; b < elem_size; ++b) {
      bytes[i * elem_size + b] = static_cast<uint8_t>(kByteSeed + i * kByteStride + b);
    }
  }
}

// BatchToSpaceND only generalises the rank; for a rank four tensor it scatters the batch back into
// the two spatial block factors exactly as batch_to_space does. The batch of an input element is
// n + out_batch * block_idx, the order batch_to_space_base.c builds it in (bh * block_w * out_n +
// bw * out_n + n) and the one armc's own reference case uses.
void BuildReference(const void *in, void *ref, size_t elem_size, const Crops &crops, int batch) {
  const auto *src = static_cast<const uint8_t *>(in);
  auto *dst = static_cast<uint8_t *>(ref);
  const auto out_shape = OutShape(crops, batch);
  size_t out_idx = 0;
  for (int n = 0; n < out_shape[kBatchDim]; ++n) {
    for (int h = 0; h < out_shape[kHeightDim]; ++h) {
      for (int w = 0; w < out_shape[kWidthDim]; ++w) {
        for (int c = 0; c < out_shape[kChannelDim]; ++c) {
          const int h_orig = h + crops[kCropTop];
          const int w_orig = w + crops[kCropLeft];
          const int block_idx = (h_orig % kBlockH) * kBlockW + (w_orig % kBlockW);
          const int batch_idx = n + out_shape[kBatchDim] * block_idx;
          const size_t in_idx =
            ((static_cast<size_t>(batch_idx) * kHeight + h_orig / kBlockH) * kWidth + w_orig / kBlockW) * kChannel + c;
          std::memcpy(dst + out_idx * elem_size, src + in_idx * elem_size, elem_size);
          ++out_idx;
        }
      }
    }
  }
}
}  // namespace

class TestDSP_BatchToSpaceND : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, const Crops &crops, int batch = kBatch) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    const size_t elem_size = lite::DataTypeSize(dtype);
    const auto out_shape = OutShape(crops, batch);
    const auto out_count =
      static_cast<size_t>(out_shape[kBatchDim]) * out_shape[kHeightDim] * out_shape[kWidthDim] * out_shape[kChannelDim];

    auto *param = CreateParam(crops);
    ASSERT_NE(param, nullptr);

    auto *input = new lite::Tensor(dtype, {batch, kHeight, kWidth, kChannel}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    FillInput(input->MutableData(), elem_size, batch);
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), kOutSentinel, out_count * elem_size);
    outputs.push_back(output);

    std::vector<uint8_t> ref(out_count * elem_size);
    BuildReference(input->MutableData(), ref.data(), elem_size, crops, batch);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BatchToSpaceND};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(output->MutableData(), ref.data(), ref.size()))
      << "batch_to_space_nd output mismatch (dtype=" << static_cast<int>(dtype) << " batch=" << batch << " crops=["
      << crops[kCropTop] << ", " << crops[kCropBottom] << ", " << crops[kCropLeft] << ", " << crops[kCropRight] << "])";

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // A contract violation has to be refused by CheckSpecs so the creator returns nullptr and the
  // scheduler falls back to the CPU kernel.
  void ExpectRejected(const std::vector<int> &in_shape, const std::vector<int> &out_shape, const Crops &crops) {
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(crops);
    ASSERT_NE(param, nullptr);
    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, in_shape, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_BatchToSpaceND};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;

    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
  }
};

// FT04 covers int16, int32, fp16, fp32 and complex64; every dtype needs its own case.
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Int16) { RunCase(kNumberTypeInt16, kNoCrops); }
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Int32) { RunCase(kNumberTypeInt32, kNoCrops); }
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Fp16) { RunCase(kNumberTypeFloat16, kNoCrops); }
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Fp32) { RunCase(kNumberTypeFloat32, kNoCrops); }
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Complex64) { RunCase(kNumberTypeComplex64, kNoCrops); }
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Fp32WithCrops) { RunCase(kNumberTypeFloat32, kUnevenCrops); }
// Output batch above one: the batch a kernel reads is n + out_batch * block_idx, so a single output
// batch would leave that arithmetic unexercised.
TEST_F(TestDSP_BatchToSpaceND, BatchToSpaceND_Fp32MultiBatch) { RunCase(kNumberTypeFloat32, kNoCrops, kBatchMulti); }

// Negative cases: these shapes, crops or parameters cannot describe a device launch.
TEST_F(TestDSP_BatchToSpaceND, RejectsRank3Input) {
  ExpectRejected({kBatch, kHeight, kWidth}, {kOutBatch, kHeight * kBlockH, kWidth * kBlockW}, kNoCrops);
}
TEST_F(TestDSP_BatchToSpaceND, RejectsBatchNotMultipleOfBlockArea) {
  ExpectRejected({kBatch - 1, kHeight, kWidth, kChannel}, {1, kHeight * kBlockH, kWidth * kBlockW, kChannel}, kNoCrops);
}
TEST_F(TestDSP_BatchToSpaceND, RejectsNegativeCrops) {
  ExpectRejected({kBatch, kHeight, kWidth, kChannel}, {kOutBatch, kHeight * kBlockH + 1, kWidth * kBlockW, kChannel},
                 {-1, 0, 0, 0});
}
TEST_F(TestDSP_BatchToSpaceND, RejectsOutputShapeMismatch) {
  ExpectRejected({kBatch, kHeight, kWidth, kChannel}, {kOutBatch, kHeight * kBlockH - 1, kWidth * kBlockW, kChannel},
                 kNoCrops);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
