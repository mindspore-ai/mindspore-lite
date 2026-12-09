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
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The device cuts the activation into channel_num blocks of equal length taken
// from the front of the buffer, so the run cases dress the activation as
// {channel, element} and one channel is one row.
constexpr int64_t kChannelNum = 8;
constexpr int64_t kChannelSize = 64;
constexpr int64_t kLength = kChannelNum * kChannelSize;
// The bounds of channel c. The ceiling creeps by a fifth, which keeps every
// channel's zero point clear of the half way mark a rounding would disagree at.
constexpr float kBoundFloor = -2.0f;
constexpr float kBoundFloorStep = 0.5f;
constexpr float kBoundCeil = 3.0f;
constexpr float kBoundCeilStep = 0.2f;
// What the kernel hands the device for num_bits=8 and narrow_range=false.
constexpr int kQuantMin = 0;
constexpr int kQuantMax = 255;
constexpr int kQuantLevels = kQuantMax - kQuantMin;
// A value one quarter of a step past a grid point: the rounding the kernel does
// has a quarter of a step of slack on one side and three quarters on the other,
// so neither side can land on the half way point where two grid points are
// equally near.
constexpr float kGridQuarter = 0.25f;
// Every fourth grid point, which walks a row across the whole grid in
// kChannelSize steps.
constexpr int64_t kGridStride = 4;
// How far past the bounds the two clipping rows reach, in steps.
constexpr float kClipReach = 2.0f;
constexpr float kFp32ErrBound = 1e-4f;
// A half width result is the grid value rounded to binary16 once more. The bound has to stay under one step of
// the grid (~0.02 here): a result that landed on the neighbour step differs by a whole step, and a bound wider
// than that would let it through.
constexpr float kFp16ErrBound = 1e-2f;
constexpr size_t kBoundStackHeight = 2;

// The grid a pair of bounds stands for, exactly as the kernel reads it.
struct Grid {
  float step = 0.0f;
  int zero_point = 0;
  float near_min = 0.0f;
  float near_max = 0.0f;
};

Grid MakeGrid(float min_bound, float max_bound) {
  Grid grid;
  grid.step = (max_bound - min_bound) / static_cast<float>(kQuantLevels);
  const float raw_zp = static_cast<float>(kQuantMin) - min_bound / grid.step;
  grid.zero_point = static_cast<int>(
    std::floor(std::fmin(std::fmax(raw_zp, static_cast<float>(kQuantMin)), static_cast<float>(kQuantMax)) + 0.5f));
  grid.near_min = static_cast<float>(kQuantMin - grid.zero_point) * grid.step;
  grid.near_max = static_cast<float>(kQuantMax - grid.zero_point) * grid.step;
  return grid;
}

float ChannelMin(int64_t channel) { return kBoundFloor - kBoundFloorStep * static_cast<float>(channel); }

float ChannelMax(int64_t channel) { return kBoundCeil + kBoundCeilStep * static_cast<float>(channel); }

// The reference the device implements: clip into the range the grid covers, snap
// to the grid, and come back. The rounding goes away from zero, as roundf does.
float FakeQuantReference(float value, const Grid &grid) {
  const float clipped = std::fmin(std::fmax(value, grid.near_min), grid.near_max);
  return std::round((clipped - grid.near_min) / grid.step) * grid.step + grid.near_min;
}

// One row of a channel. Three quarters of the row sits a quarter of a step past
// a grid point, inside the range; the rest is pushed past either bound so that
// the clipping is checked against the ends of the grid rather than inferred
// from a value that happened to stay inside.
float ChannelValue(int64_t index, const Grid &grid) {
  const int64_t inside = (kChannelSize * 3) / 4;
  if (index < inside) {
    return grid.near_min + static_cast<float>(kGridStride * index) * grid.step + kGridQuarter * grid.step;
  }
  const int64_t outside = index - inside;
  const float reach = (static_cast<float>(outside) + kClipReach) * grid.step;
  return (outside % 2 == 0) ? grid.near_min - reach : grid.near_max + reach;
}
}  // namespace

class TestDSP_FakeQuantWithMinMaxVarsPerChannel : public DSPCommonTest {
 public:
  void RunPerChannelCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    std::vector<lite::Tensor *> owned;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FakeQuantWithMinMaxVarsPerChannel;

    // The grid each row is written against, and the bounds as the buffer holds
    // them: a half width case sees its bounds rounded once on the way in.
    std::vector<Grid> grids;
    auto *input = new lite::Tensor(dtype, {static_cast<int>(kChannelNum), static_cast<int>(kChannelSize)}, NHWC,
                                   lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *bounds = new lite::Tensor(dtype, {static_cast<int>(kBoundStackHeight), static_cast<int>(kChannelNum)}, NHWC,
                                    lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, bounds->MallocData(allocator_));
    for (int64_t channel = 0; channel < kChannelNum; ++channel) {
      StoreValue(bounds, channel, dtype, ChannelMin(channel));
      StoreValue(bounds, kChannelNum + channel, dtype, ChannelMax(channel));
      grids.push_back(MakeGrid(LoadValue(bounds, channel, dtype), LoadValue(bounds, kChannelNum + channel, dtype)));
    }
    for (int64_t channel = 0; channel < kChannelNum; ++channel) {
      for (int64_t index = 0; index < kChannelSize; ++index) {
        StoreValue(input, channel * kChannelSize + index, dtype, ChannelValue(index, grids[channel]));
      }
    }
    owned.push_back(input);
    owned.push_back(bounds);
    inputs.push_back(input);
    inputs.push_back(bounds);

    auto *output = new lite::Tensor(dtype, {static_cast<int>(kChannelNum), static_cast<int>(kChannelSize)}, NHWC,
                                    lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);
    owned.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_FakeQuantWithMinMaxVarsPerChannel};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t channel = 0; channel < kChannelNum; ++channel) {
      for (int64_t index = 0; index < kChannelSize; ++index) {
        const int64_t element = channel * kChannelSize + index;
        const float expected =
          FakeQuantReference(LoadValue(input, element, dtype), grids[static_cast<size_t>(channel)]);
        const float got = LoadValue(output, element, dtype);
        ASSERT_LE(std::fabs(got - expected), tolerance) << "fake_quant_per_channel differs at element " << element;
      }
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : owned) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  // A key the registry holds nothing for.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_FakeQuantWithMinMaxVarsPerChannel};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description the kernel turns down:
  // the activation laid out as a case asks for, with bounds for channel_num
  // channels. An empty shape stands for the activation left out of the operator
  // altogether, which is what the arity check is there for.
  void ExpectRejected(TypeId dtype, TypeId bound_dtype, const std::vector<int> &in_shape, int64_t channel_num) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    std::vector<lite::Tensor *> owned;
    const std::vector<int> shape = in_shape.empty() ? std::vector<int>{1} : in_shape;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_FakeQuantWithMinMaxVarsPerChannel;

    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    owned.push_back(input);
    if (!in_shape.empty()) {
      inputs.push_back(input);
    }

    auto *bounds = new lite::Tensor(bound_dtype, {static_cast<int>(kBoundStackHeight), static_cast<int>(channel_num)},
                                    NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, bounds->MallocData(allocator_));
    for (int64_t channel = 0; channel < channel_num; ++channel) {
      StoreValue(bounds, channel, bound_dtype, ChannelMin(channel));
      StoreValue(bounds, channel_num + channel, bound_dtype, ChannelMax(channel));
    }
    owned.push_back(bounds);
    inputs.push_back(bounds);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);
    owned.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                             schema::PrimitiveType_FakeQuantWithMinMaxVarsPerChannel};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete ctx;
    for (auto *tensor : owned) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

 private:
  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    if (dtype == kNumberTypeFloat32) {
      return reinterpret_cast<const float *>(tensor->data())[index];
    }
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    }
    reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
  }
};

TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, Fp32) { RunPerChannelCase(kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, Fp16) { RunPerChannelCase(kNumberTypeFloat16, kFp16ErrBound); }

TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
// The bounds carry the activation's own width, which is the width the device
// reads them in.
TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, BoundWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat16, kNumberTypeFloat32,
                 {static_cast<int>(kChannelNum), static_cast<int>(kChannelSize)}, kChannelNum);
}
// A count of channels the activation cannot be cut into.
TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, IndivisibleLengthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {static_cast<int>(kLength)}, 6);
}
// The channel axis belongs at the front. A channel that trails would have its
// elements read against another channel's grid.
TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, ChannelLastIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32,
                 {static_cast<int>(kChannelSize), static_cast<int>(kChannelNum)}, kChannelNum);
}
// The bounds without the activation they belong to.
TEST_F(TestDSP_FakeQuantWithMinMaxVarsPerChannel, MissingActivationIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {}, kChannelNum);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
