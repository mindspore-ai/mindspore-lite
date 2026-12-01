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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/kernel/depth_to_space.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/depth_to_space_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
// The armc case spreads 8x8x4 over 16x16 with a block of 2, which is the shape kept here.
constexpr int kBatch = 1;
constexpr int kInHeight = 8;
constexpr int kInWidth = 8;
constexpr int kInChannels = 4;
constexpr int kOutHeight = 16;
constexpr int kOutWidth = 16;
constexpr int kOutChannels = 1;
constexpr int kBlock = 2;
constexpr int kTripleBlock = 3;
constexpr int kSmallSide = 4;
constexpr int kPairBatch = 2;
constexpr int kSingleDim = 1;
constexpr int kNineChannels = 9;
constexpr int kEightChannels = 8;
constexpr int kTwoOutChannels = 2;
// A dimension the shape inference could not settle, which Run has to refuse before it takes any pointer.
constexpr int kUnknownDim = -1;
// Channels a block of 2 does not divide, so no arrangement of them makes up a block.
constexpr int kSixChannels = 6;
// Depth to space takes the channels of a block and lays them out as a block of cells. The two orders
// differ in whether the channel of a cell varies fastest with the row or with the position in the block.
constexpr int kModeDcr = 0;
constexpr int kModeCrd = 1;
constexpr int kModeUnknown = 2;
constexpr int kNoBlock = 0;
// A block holds block * block channels of the input for one channel of the output.
constexpr int kBlockSides = 2;
// Which of the two positions in a block a remainder names.
constexpr int kRowOfABlock = 0;
constexpr int kColumnOfABlock = 1;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;

OpParameter *MakeDepthToSpaceParameter(int block_size, int mode) {
  // LiteKernel::~LiteKernel() releases op_parameter_ with free(), so it has to come from malloc.
  auto *param = reinterpret_cast<DepthToSpaceParameter *>(malloc(sizeof(DepthToSpaceParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(DepthToSpaceParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_DepthToSpace);
  param->block_size_ = block_size;
  param->mode_ = mode;
  return reinterpret_cast<OpParameter *>(param);
}

// The value of element i, different for every i these cases reach, so that a cell moved to the wrong
// place cannot be hidden by an equal neighbour.
double ElementValue(int64_t index) { return static_cast<double>(index); }

void WriteElement(void *buffer, size_t index, TypeId dtype, double value) {
  const auto scalar = static_cast<float>(value);
  switch (dtype) {
    case kNumberTypeInt16: {
      auto *data = reinterpret_cast<int16_t *>(buffer);
      data[index] = static_cast<int16_t>(value);
      return;
    }
    case kNumberTypeInt32: {
      auto *data = reinterpret_cast<int32_t *>(buffer);
      data[index] = static_cast<int32_t>(value);
      return;
    }
    case kNumberTypeFloat16: {
      auto *data = reinterpret_cast<uint16_t *>(buffer);
      data[index] = Fp32ToFp16(scalar);
      return;
    }
    case kNumberTypeComplex64: {
      auto *data = reinterpret_cast<float *>(buffer);
      data[index * kComplexComponents] = scalar;
      data[index * kComplexComponents + kImagOffset] = -scalar;
      return;
    }
    default: {
      auto *data = reinterpret_cast<float *>(buffer);
      data[index] = scalar;
      return;
    }
  }
}

lite::Tensor *MakeDataTensor(TypeId dtype, const std::vector<int> &shape, const std::shared_ptr<DSPAllocator> &alloc) {
  // An allocation that throws never yields nullptr, so the allocation is asked not to throw and the branch
  // below is one that can actually run.
  auto *tensor = new (std::nothrow) lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  if (tensor->MallocData(alloc) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    WriteElement(tensor->MutableData(), static_cast<size_t>(i), dtype, ElementValue(i));
  }
  return tensor;
}

// The cell of the output one channel of the input ends up in. A channel of the input names a position in
// the block it belongs to, and DCR and CRD disagree on which of the two orders that position is read in.
void OutputCell(int in_y, int in_x, int channel, int out_channels, int block, int mode, int *out_y, int *out_x,
                int *out_channel) {
  int offset = 0;
  if (mode == kModeDcr) {
    offset = channel / out_channels;
    *out_channel = channel % out_channels;
  } else {
    const auto block_square = block * block;
    offset = channel % block_square;
    *out_channel = channel / block_square;
  }
  const int block_side[kBlockSides] = {offset / block, offset % block};
  *out_y = in_y * block + block_side[kRowOfABlock];
  *out_x = in_x * block + block_side[kColumnOfABlock];
}

void ReferenceOutput(const lite::Tensor *input, lite::Tensor *reference, int block, int mode) {
  const auto &in_shape = input->shape();
  const auto &out_shape = reference->shape();
  const auto batch = in_shape[kBatchDim];
  const auto in_h = in_shape[kHeightDim];
  const auto in_w = in_shape[kWidthDim];
  const auto in_c = in_shape[kChannelDim];
  const auto out_h = out_shape[kHeightDim];
  const auto out_w = out_shape[kWidthDim];
  const auto out_c = out_shape[kChannelDim];
  for (int n = 0; n < batch; ++n) {
    for (int y = 0; y < in_h; ++y) {
      for (int x = 0; x < in_w; ++x) {
        for (int c = 0; c < in_c; ++c) {
          int out_y = 0;
          int out_x = 0;
          int out_channel = 0;
          OutputCell(y, x, c, out_c, block, mode, &out_y, &out_x, &out_channel);
          const auto source = (static_cast<size_t>(n) * in_h + y) * in_w * in_c + static_cast<size_t>(x) * in_c + c;
          const auto target = (static_cast<size_t>(n) * out_h + out_y) * out_w * out_c + out_x * out_c + out_channel;
          WriteElement(reference->MutableData(), target, reference->data_type(),
                       ElementValue(static_cast<int64_t>(source)));
        }
      }
    }
  }
}

size_t FirstDifferentElement(const lite::Tensor *output, const lite::Tensor *reference) {
  const auto elem_size = lite::DataTypeSize(output->data_type());
  const auto total = static_cast<size_t>(output->ElementsNum()) * elem_size;
  auto *actual = reinterpret_cast<const uint8_t *>(output->data());
  auto *expected = reinterpret_cast<const uint8_t *>(reference->data());
  const auto first_difference = std::mismatch(actual, actual + total, expected);
  return static_cast<size_t>(std::distance(actual, first_difference.first)) / elem_size;
}
}  // namespace

class TestDSP_DepthToSpace : public DSPCommonTest {
 public:
  void RunDepthToSpace(TypeId dtype, int block, int mode, const std::vector<int> &input_shape,
                       const std::vector<int> &output_shape) {
    InitDSPRuntime();
    auto *input = MakeDataTensor(dtype, input_shape, allocator_);
    ASSERT_NE(input, nullptr);
    auto *output = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
    std::memset(output->MutableData(), 0, static_cast<size_t>(output->ElementsNum()) * lite::DataTypeSize(dtype));
    auto *reference = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(reference->MallocData(allocator_), lite::RET_OK);
    ReferenceOutput(input, reference, block, mode);

    auto *param = MakeDepthToSpaceParameter(block, mode);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_DepthToSpace};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto bad_element = FirstDifferentElement(output, reference);
    ASSERT_EQ(bad_element, static_cast<size_t>(output->ElementsNum())) << "output element " << bad_element;

    delete kernel;
    delete ctx;
    delete input;
    delete output;
    delete reference;
    UninitDSPRuntime();
  }

  void ExpectDeclined(TypeId dtype, int block, int mode, const std::vector<int> &input_shape,
                      const std::vector<int> &output_shape) {
    InitDSPRuntime();
    auto *input = MakeDataTensor(dtype, input_shape, allocator_);
    ASSERT_NE(input, nullptr);
    auto *output = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
    auto *param = MakeDepthToSpaceParameter(block, mode);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_DepthToSpace};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // A graph whose output shape was unknown at creation reaches Run without CheckSpecs having run, and a
  // resized graph may skip Prepare. These cases build the kernel directly, which is that path, and no device
  // buffer is needed because the geometry is settled before any pointer is taken.
  void ExpectRunRejected(TypeId dtype, int block, int mode, const std::vector<int> &input_shape,
                         const std::vector<int> &output_shape) {
    auto *input = new lite::Tensor(dtype, input_shape, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    auto *param = MakeDepthToSpaceParameter(block, mode);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    {
      // The kernel takes the parameter over, so it is released where the kernel is.
      kernel::DepthToSpaceDSPKernel kernel(reinterpret_cast<OpParameter *>(param), {input}, {output}, ctx);
      EXPECT_EQ(kernel.Run(), lite::RET_ERROR);
    }
    delete ctx;
    delete input;
    delete output;
  }
};

TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp32_Dcr) {
  RunDepthToSpace(kNumberTypeFloat32, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                  {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp32_Crd) {
  RunDepthToSpace(kNumberTypeFloat32, kBlock, kModeCrd, {kBatch, kInHeight, kInWidth, kInChannels},
                  {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp16_Dcr) {
  RunDepthToSpace(kNumberTypeFloat16, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                  {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Int16_Dcr) {
  RunDepthToSpace(kNumberTypeInt16, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                  {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Int32_Crd) {
  RunDepthToSpace(kNumberTypeInt32, kBlock, kModeCrd, {kBatch, kInHeight, kInWidth, kInChannels},
                  {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Complex64_Crd) {
  RunDepthToSpace(kNumberTypeComplex64, kBlock, kModeCrd, {kBatch, kInHeight, kInWidth, kInChannels},
                  {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp32_TripleBlock) {
  // A block of 3 turns 9 channels into 1 and grows each side by 3.
  RunDepthToSpace(kNumberTypeFloat32, kTripleBlock, kModeDcr, {kBatch, kSmallSide, kSmallSide, kNineChannels},
                  {kBatch, kSmallSide * kTripleBlock, kSmallSide * kTripleBlock, kSingleDim});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp32_TwoBatches) {
  RunDepthToSpace(kNumberTypeFloat32, kBlock, kModeCrd, {kPairBatch, kSmallSide, kSmallSide, kInChannels},
                  {kPairBatch, kSmallSide * kBlock, kSmallSide * kBlock, kOutChannels});
}

TEST_F(TestDSP_DepthToSpace, DepthToSpace_ChannelsNotCoveringBlockIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kSixChannels},
                 {kBatch, kOutHeight, kOutWidth, kSingleDim});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_UnknownModeIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kBlock, kModeUnknown, {kBatch, kInHeight, kInWidth, kInChannels},
                 {kBatch, kOutHeight, kOutWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_WithoutBlockIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kNoBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                 {kBatch, kInHeight, kInWidth, kInChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_OutputThatDoesNotFollowIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                 {kBatch, kInHeight, kInWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_ThreeDimensionalInputIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kBlock, kModeDcr, {kInHeight, kInWidth, kInChannels},
                 {kOutHeight, kOutWidth, kOutChannels});
}

// Run settles the geometry again for a graph whose shapes were not known at creation.
TEST_F(TestDSP_DepthToSpace, DepthToSpace_RunRejectsOutputThatDoesNotFollow) {
  ExpectRunRejected(kNumberTypeFloat32, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                    {kBatch, kInHeight, kInWidth, kOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_RunRejectsUninferredShape) {
  ExpectRunRejected(kNumberTypeFloat32, kBlock, kModeDcr, {kBatch, kInHeight, kInWidth, kInChannels},
                    {kUnknownDim, kOutHeight, kOutWidth, kOutChannels});
}

// Two output channels: with one channel both orders name the same cell, so only a shape carrying more than
// one channel can tell the two modes apart.
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp32_DcrTwoChannels) {
  RunDepthToSpace(kNumberTypeFloat32, kBlock, kModeDcr, {kBatch, kSmallSide, kSmallSide, kEightChannels},
                  {kBatch, kSmallSide * kBlock, kSmallSide * kBlock, kTwoOutChannels});
}
TEST_F(TestDSP_DepthToSpace, DepthToSpace_Fp32_CrdTwoChannels) {
  RunDepthToSpace(kNumberTypeFloat32, kBlock, kModeCrd, {kBatch, kSmallSide, kSmallSide, kEightChannels},
                  {kBatch, kSmallSide * kBlock, kSmallSide * kBlock, kTwoOutChannels});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
