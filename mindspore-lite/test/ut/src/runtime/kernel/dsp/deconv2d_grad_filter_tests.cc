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
#include <memory>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/conv_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
// The gradient and the input of the forward pass are NHWC; the filter this writes is [output channel,
// kernel height, kernel width, input channel].
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
constexpr size_t kFilterOutChannelIdx = 0;
constexpr size_t kFilterInChannelIdx = 3;
// Small exact values, so that the difference against the DSP comes from the accumulation order rather
// than from the way a half is stored.
constexpr float kValueStep = 0.5f;
constexpr int kValueCycle = 5;
constexpr int kValueMiddle = 2;
// The result buffer starts away from zero, so a DSP that adds into it instead of writing it shows up as
// a mismatch rather than as a read of whatever the allocator happened to leave behind.
constexpr float kSentinelValue = 1.0f;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;

struct Geometry {
  int batch;
  int in_h;
  int in_w;
  int in_c;
  int out_h;
  int out_w;
  int out_c;
  int kernel_h;
  int kernel_w;
  int stride_h;
  int stride_w;
  int pad_h;
  int pad_w;
  int dilation_h;
  int dilation_w;
  int group;
};

// A 3x3 transposed conv over 3x3x4 spreads to 5x5x4.
Geometry MakeGeometry() {
  auto geometry = Geometry();
  geometry.batch = 2;
  geometry.in_h = 3;
  geometry.in_w = 3;
  geometry.in_c = 4;
  geometry.out_h = 5;
  geometry.out_w = 5;
  geometry.out_c = 4;
  geometry.kernel_h = 3;
  geometry.kernel_w = 3;
  geometry.stride_h = 1;
  geometry.stride_w = 1;
  geometry.pad_h = 0;
  geometry.pad_w = 0;
  geometry.dilation_h = 1;
  geometry.dilation_w = 1;
  geometry.group = 1;
  return geometry;
}

std::vector<int> GradientShape(const Geometry &geometry) {
  return {geometry.batch, geometry.out_h, geometry.out_w, geometry.out_c};
}

std::vector<int> InputShape(const Geometry &geometry) {
  return {geometry.batch, geometry.in_h, geometry.in_w, geometry.in_c};
}

std::vector<int> FilterShape(const Geometry &geometry) {
  return {geometry.out_c, geometry.kernel_h, geometry.kernel_w, geometry.in_c / geometry.group};
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so it has to come from malloc.
ConvParameter *MakeConvParameter(const Geometry &geometry) {
  auto *param = reinterpret_cast<ConvParameter *>(malloc(sizeof(ConvParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(ConvParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_DeConv2DGradFilter);
  param->kernel_h_ = geometry.kernel_h;
  param->kernel_w_ = geometry.kernel_w;
  param->stride_h_ = geometry.stride_h;
  param->stride_w_ = geometry.stride_w;
  param->pad_u_ = geometry.pad_h;
  param->pad_d_ = geometry.pad_h;
  param->pad_l_ = geometry.pad_w;
  param->pad_r_ = geometry.pad_w;
  param->dilation_h_ = geometry.dilation_h;
  param->dilation_w_ = geometry.dilation_w;
  param->group_ = geometry.group;
  param->pad_mode_ = Pad_valid;
  return param;
}

lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape, int seed,
                         const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  if (dtype == kNumberTypeFloat32) {
    auto *data = reinterpret_cast<float *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      data[i] = static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) * kValueStep;
    }
  } else {
    auto *data = reinterpret_cast<uint16_t *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      const auto value =
        static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) * kValueStep;
      data[i] = Fp32ToFp16(value);
    }
  }
  return tensor;
}

lite::Tensor *MakeSentinelTensor(TypeId dtype, const std::vector<int> &shape,
                                 const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = static_cast<size_t>(tensor->ElementsNum());
  if (dtype == kNumberTypeFloat32) {
    auto *data = reinterpret_cast<float *>(tensor->MutableData());
    std::fill(data, data + count, kSentinelValue);
  } else {
    auto *data = reinterpret_cast<uint16_t *>(tensor->MutableData());
    std::fill(data, data + count, Fp32ToFp16(kSentinelValue));
  }
  return tensor;
}

std::vector<float> FloatValues(const lite::Tensor *tensor) {
  const auto count = static_cast<size_t>(tensor->ElementsNum());
  auto values = std::vector<float>(count, 0.0f);
  if (tensor->data_type() == kNumberTypeFloat32) {
    auto *data = reinterpret_cast<const float *>(tensor->data());
    (void)std::copy(data, data + count, values.begin());
    return values;
  }
  auto *data = reinterpret_cast<const uint16_t *>(tensor->data());
  (void)std::transform(data, data + count, values.begin(), [](uint16_t half) { return Fp16ToFp32(half); });
  return values;
}

// One position of the filter collects, over every batch and every cell of the input, the product of the
// input value there with the gradient of the output cell its window reached. Only the plain, ungrouped
// case is computed here: a grouped filter is laid out by groups, which the kernel declines.
void ReferenceFilter(const std::vector<float> &dy, const std::vector<float> &x, const Geometry &geometry,
                     std::vector<float> *dw) {
  for (int n = 0; n < geometry.batch; ++n) {
    for (int ih = 0; ih < geometry.in_h; ++ih) {
      for (int iw = 0; iw < geometry.in_w; ++iw) {
        for (int ci = 0; ci < geometry.in_c; ++ci) {
          const auto x_value =
            x[static_cast<size_t>((n * geometry.in_h + ih) * geometry.in_w + iw) * geometry.in_c + ci];
          for (int co = 0; co < geometry.out_c; ++co) {
            for (int kh = 0; kh < geometry.kernel_h; ++kh) {
              for (int kw = 0; kw < geometry.kernel_w; ++kw) {
                const int oh = ih * geometry.stride_h + kh * geometry.dilation_h - geometry.pad_h;
                const int ow = iw * geometry.stride_w + kw * geometry.dilation_w - geometry.pad_w;
                if (oh < 0 || oh >= geometry.out_h || ow < 0 || ow >= geometry.out_w) {
                  continue;
                }
                const auto dy_value =
                  dy[static_cast<size_t>((n * geometry.out_h + oh) * geometry.out_w + ow) * geometry.out_c + co];
                const auto target =
                  static_cast<size_t>(((co * geometry.kernel_h + kh) * geometry.kernel_w + kw) * geometry.in_c + ci);
                (*dw)[target] += dy_value * x_value;
              }
            }
          }
        }
      }
    }
  }
}

// The first element the DSP left further from the reference than the tolerance of its type.
size_t FirstOffendingElement(const lite::Tensor &tensor, const std::vector<float> &expected, float tolerance) {
  const auto actual = FloatValues(&tensor);
  auto offsets = std::vector<float>(actual.size(), 0.0f);
  (void)std::transform(actual.begin(), actual.end(), expected.begin(), offsets.begin(),
                       [](float value, float want) { return std::fabs(value - want); });
  const auto offender =
    std::find_if(offsets.begin(), offsets.end(), [tolerance](float diff) { return diff > tolerance; });
  return static_cast<size_t>(std::distance(offsets.begin(), offender));
}
}  // namespace

class TestDSP_DeConv2DGradFilter : public DSPCommonTest {
 public:
  void ExpectCase(TypeId dtype, const Geometry &geometry, float tolerance) {
    InitDSPRuntime();
    auto *dy = MakeTensor(dtype, GradientShape(geometry), 0, allocator_);
    auto *x = MakeTensor(dtype, InputShape(geometry), 3, allocator_);
    auto *dw = MakeSentinelTensor(dtype, FilterShape(geometry), allocator_);
    ASSERT_NE(dy, nullptr);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(dw, nullptr);
    auto *param = MakeConvParameter(geometry);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_DeConv2DGradFilter};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({dy, x}, {dw}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = std::vector<float>(static_cast<size_t>(dw->ElementsNum()), 0.0f);
    ReferenceFilter(FloatValues(dy), FloatValues(x), geometry, &expected);
    const auto bad_element = FirstOffendingElement(*dw, expected, tolerance);
    ASSERT_EQ(bad_element, expected.size()) << "filter gradient element " << bad_element;

    delete kernel;
    delete ctx;
    delete dy;
    delete x;
    delete dw;
    UninitDSPRuntime();
  }

  // A setting the DSP is not told about has to be declined, so that the scheduler keeps the tensor on
  // CPU rather than reading a filter the DSP filled another way.
  void ExpectDeclined(const Geometry &geometry, TypeId dtype, int pad_d, int pad_r, int group, bool same_pad,
                      const std::vector<int> &filter_shape) {
    InitDSPRuntime();
    auto *dy = MakeTensor(dtype, GradientShape(geometry), 0, allocator_);
    auto *x = MakeTensor(dtype, InputShape(geometry), 3, allocator_);
    auto *dw = MakeSentinelTensor(dtype, filter_shape, allocator_);
    ASSERT_NE(dy, nullptr);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(dw, nullptr);
    auto *param = MakeConvParameter(geometry);
    ASSERT_NE(param, nullptr);
    param->pad_d_ = pad_d;
    param->pad_r_ = pad_r;
    param->group_ = group;
    if (same_pad) {
      param->pad_mode_ = Pad_same;
    }
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_DeConv2DGradFilter};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({dy, x}, {dw}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete dy;
    delete x;
    delete dw;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_Fp32) {
  ExpectCase(kNumberTypeFloat32, MakeGeometry(), kFp32ErrBound);
}
// The input and the gradient of the next layer carry different channel counts here. A case that handed the
// two over the other way round would still fill a buffer of the same size when both are four, so only an
// asymmetric geometry can catch the two arguments being swapped.
TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_Fp32_AsymmetricChannels) {
  auto geometry = MakeGeometry();
  geometry.in_c = 6;
  geometry.out_c = 4;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_Fp16) {
  // The reference accumulates in fp32, the way the armc half-precision case checks it.
  ExpectCase(kNumberTypeFloat16, MakeGeometry(), kFp16ErrBound);
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_Fp32_StrideAndPad) {
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 3;
  geometry.in_w = 3;
  geometry.in_c = 2;
  geometry.out_h = 5;
  geometry.out_w = 5;
  geometry.out_c = 2;
  geometry.stride_h = 2;
  geometry.stride_w = 2;
  geometry.pad_h = 1;
  geometry.pad_w = 1;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_Fp32_Dilated) {
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 3;
  geometry.in_w = 3;
  geometry.in_c = 2;
  geometry.out_h = 5;
  geometry.out_w = 5;
  geometry.out_c = 2;
  geometry.kernel_h = 2;
  geometry.kernel_w = 2;
  geometry.dilation_h = 2;
  geometry.dilation_w = 2;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_AsymmetricPadIsDeclined) {
  auto geometry = MakeGeometry();
  ExpectDeclined(geometry, kNumberTypeFloat32, 1, 1, geometry.group, false, FilterShape(geometry));
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_SamePadIsDeclined) {
  auto geometry = MakeGeometry();
  ExpectDeclined(geometry, kNumberTypeFloat32, geometry.pad_h, geometry.pad_w, geometry.group, true,
                 FilterShape(geometry));
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_GroupedIsDeclined) {
  auto geometry = MakeGeometry();
  ExpectDeclined(geometry, kNumberTypeFloat32, geometry.pad_h, geometry.pad_w, 2, false, FilterShape(geometry));
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_FilterOfAnotherLayoutIsDeclined) {
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 3;
  geometry.in_w = 3;
  geometry.in_c = 2;
  geometry.out_h = 4;
  geometry.out_w = 4;
  geometry.out_c = 3;
  geometry.kernel_h = 2;
  geometry.kernel_w = 2;
  // The same count of values in the order a forward conv keeps its filter: this one leads with the input
  // channels, which only tells apart from the output channels when the two differ.
  auto filter = FilterShape(geometry);
  std::swap(filter[kFilterOutChannelIdx], filter[kFilterInChannelIdx]);
  ExpectDeclined(geometry, kNumberTypeFloat32, geometry.pad_h, geometry.pad_w, geometry.group, false, filter);
}

TEST_F(TestDSP_DeConv2DGradFilter, DeConv2DGradFilter_GradientThatDoesNotFollowIsDeclined) {
  InitDSPRuntime();
  auto geometry = MakeGeometry();
  geometry.out_h = 4;
  geometry.out_w = 4;
  auto *dy = MakeTensor(kNumberTypeFloat32, GradientShape(geometry), 0, allocator_);
  auto *x = MakeTensor(kNumberTypeFloat32, InputShape(geometry), 3, allocator_);
  auto *dw = MakeSentinelTensor(kNumberTypeFloat32, FilterShape(geometry), allocator_);
  ASSERT_NE(dy, nullptr);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(dw, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  // A 3x3 input spread by a 3x3 filter reaches 5 cells to a side; a gradient of 4 is not what this conv
  // produced, and the windows would be counted against a different picture.
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                           schema::PrimitiveType_DeConv2DGradFilter};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator({dy, x}, {dw}, reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(kernel, nullptr);

  delete ctx;
  delete dy;
  delete x;
  delete dw;
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
