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
// The input and the output are NHWC; the filter is [input channel, kernel height, kernel width, output
// channel of one group], the layout the fp32 deconvolution kernel walks it in.
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
constexpr size_t kFilterInChannelIdx = 0;
constexpr size_t kFilterHeightIdx = 1;
constexpr size_t kFilterWidthIdx = 2;
constexpr size_t kFilterOutChannelIdx = 3;
// Small exact values, so that the difference against the DSP comes from the accumulation order rather
// than from the way a half is stored.
constexpr float kValueStep = 0.5f;
constexpr int kValueCycle = 5;
constexpr int kValueMiddle = 2;
// The device adds into the output, so the kernel has to clear it first. The buffer starts away from zero
// to make a kernel that skipped the clearing show up as a mismatch.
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

// The armc case: 2 batches over 4x4x4 spread to 6x6x4 by a 3x3 filter.
Geometry MakeGeometry() {
  auto geometry = Geometry();
  geometry.batch = 2;
  geometry.in_h = 4;
  geometry.in_w = 4;
  geometry.in_c = 4;
  geometry.out_h = 6;
  geometry.out_w = 6;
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

std::vector<int> InputShape(const Geometry &geometry) {
  return {geometry.batch, geometry.in_h, geometry.in_w, geometry.in_c};
}

std::vector<int> FilterShape(const Geometry &geometry) {
  return {geometry.in_c, geometry.kernel_h, geometry.kernel_w, geometry.out_c / geometry.group};
}

std::vector<int> OutputShape(const Geometry &geometry) {
  return {geometry.batch, geometry.out_h, geometry.out_w, geometry.out_c};
}

std::vector<int> BiasShape(const Geometry &geometry) { return {geometry.out_c}; }

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so it has to come from malloc.
ConvParameter *MakeConvParameter(const Geometry &geometry) {
  auto *param = reinterpret_cast<ConvParameter *>(malloc(sizeof(ConvParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(ConvParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_Conv2dTransposeFusion);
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

// Every cell of the input spreads its channels over a window of the output, and the bias is what each
// output cell starts from. Under a group, an input channel only reaches the output channels of its own.
void ReferenceOutput(const std::vector<float> &x, const std::vector<float> &weight, const std::vector<float> &bias,
                     const Geometry &geometry, std::vector<float> *y) {
  const auto out_channels_per_group = geometry.out_c / geometry.group;
  const auto channels_per_group = geometry.in_c / geometry.group;
  for (int n = 0; n < geometry.batch; ++n) {
    for (int oy = 0; oy < geometry.out_h; ++oy) {
      for (int ox = 0; ox < geometry.out_w; ++ox) {
        for (int co = 0; co < geometry.out_c; ++co) {
          y->at(static_cast<size_t>((n * geometry.out_h + oy) * geometry.out_w + ox) * geometry.out_c + co) =
            bias[static_cast<size_t>(co)];
        }
      }
    }
  }
  for (int n = 0; n < geometry.batch; ++n) {
    for (int ih = 0; ih < geometry.in_h; ++ih) {
      for (int iw = 0; iw < geometry.in_w; ++iw) {
        for (int ci = 0; ci < geometry.in_c; ++ci) {
          const auto x_value =
            x[static_cast<size_t>((n * geometry.in_h + ih) * geometry.in_w + iw) * geometry.in_c + ci];
          const auto group_of_channel = ci / channels_per_group;
          for (int kh = 0; kh < geometry.kernel_h; ++kh) {
            for (int kw = 0; kw < geometry.kernel_w; ++kw) {
              const int oh = ih * geometry.stride_h + kh * geometry.dilation_h - geometry.pad_h;
              const int ow = iw * geometry.stride_w + kw * geometry.dilation_w - geometry.pad_w;
              if (oh < 0 || oh >= geometry.out_h || ow < 0 || ow >= geometry.out_w) {
                continue;
              }
              const auto filter_row = static_cast<size_t>((ci * geometry.kernel_h + kh) * geometry.kernel_w + kw);
              for (int co = 0; co < out_channels_per_group; ++co) {
                const auto output_channel = group_of_channel * out_channels_per_group + co;
                auto &target =
                  y->at(static_cast<size_t>((n * geometry.out_h + oh) * geometry.out_w + ow) * geometry.out_c +
                        output_channel);
                target += x_value * weight[filter_row * out_channels_per_group + co];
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

class TestDSP_Conv2dTranspose : public DSPCommonTest {
 public:
  void ExpectCase(TypeId dtype, const Geometry &geometry, float tolerance, bool with_bias) {
    InitDSPRuntime();
    auto *input = MakeTensor(dtype, InputShape(geometry), 0, allocator_);
    auto *weight = MakeTensor(dtype, FilterShape(geometry), 3, allocator_);
    auto *output = MakeSentinelTensor(dtype, OutputShape(geometry), allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(weight, nullptr);
    ASSERT_NE(output, nullptr);
    auto *bias = with_bias ? MakeTensor(dtype, BiasShape(geometry), 4, allocator_) : nullptr;
    if (with_bias) {
      ASSERT_NE(bias, nullptr);
    }
    auto *param = MakeConvParameter(geometry);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Conv2dTransposeFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto inputs = std::vector<lite::Tensor *>{input, weight};
    if (with_bias) {
      inputs.push_back(bias);
    }
    auto *kernel = creator(inputs, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = std::vector<float>(static_cast<size_t>(output->ElementsNum()), 0.0f);
    const auto no_bias = std::vector<float>(static_cast<size_t>(geometry.out_c), 0.0f);
    ReferenceOutput(FloatValues(input), FloatValues(weight), with_bias ? FloatValues(bias) : no_bias, geometry,
                    &expected);
    const auto bad_element = FirstOffendingElement(*output, expected, tolerance);
    ASSERT_EQ(bad_element, expected.size()) << "output element " << bad_element;

    delete kernel;
    delete ctx;
    delete input;
    delete weight;
    delete bias;
    delete output;
    UninitDSPRuntime();
  }

  void ExpectDeclined(const Geometry &geometry, TypeId dtype, int asymmetric_pad, int extra_output_pad) {
    InitDSPRuntime();
    auto *input = MakeTensor(dtype, InputShape(geometry), 0, allocator_);
    auto *weight = MakeTensor(dtype, FilterShape(geometry), 3, allocator_);
    auto *output = MakeSentinelTensor(dtype, OutputShape(geometry), allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(weight, nullptr);
    ASSERT_NE(output, nullptr);
    auto *param = MakeConvParameter(geometry);
    ASSERT_NE(param, nullptr);
    // The DSP is given one pad per dimension and puts it at both ends, and has no argument at all for
    // cells to add past the extent the formula gives.
    param->pad_d_ = asymmetric_pad;
    param->pad_r_ = asymmetric_pad;
    param->output_padding_h_ = extra_output_pad;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Conv2dTransposeFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, weight}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete weight;
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_Fp32) {
  ExpectCase(kNumberTypeFloat32, MakeGeometry(), kFp32ErrBound, true);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_Fp16) {
  // The reference accumulates in fp32, the way the armc half-precision case checks it.
  ExpectCase(kNumberTypeFloat16, MakeGeometry(), kFp16ErrBound, true);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_Fp32_WithoutBias) {
  ExpectCase(kNumberTypeFloat32, MakeGeometry(), kFp32ErrBound, false);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_Fp32_StrideAndPad) {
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
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound, true);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_Fp32_Dilated) {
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
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound, true);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_Fp32_Grouped) {
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 4;
  geometry.in_w = 4;
  geometry.in_c = 4;
  geometry.out_h = 5;
  geometry.out_w = 5;
  geometry.out_c = 4;
  geometry.kernel_h = 2;
  geometry.kernel_w = 2;
  geometry.group = 2;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound, true);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_AsymmetricPadIsDeclined) {
  ExpectDeclined(MakeGeometry(), kNumberTypeFloat32, 1, 0);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_ExtraOutputCellsIsDeclined) {
  ExpectDeclined(MakeGeometry(), kNumberTypeFloat32, 0, 1);
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_OutputThatDoesNotFollowIsDeclined) {
  InitDSPRuntime();
  auto geometry = MakeGeometry();
  geometry.out_h = 5;
  auto *input = MakeTensor(kNumberTypeFloat32, InputShape(geometry), 0, allocator_);
  auto *weight = MakeTensor(kNumberTypeFloat32, FilterShape(geometry), 3, allocator_);
  // A 4x4 input spread by a 3x3 filter gives 6 cells to a side, not 5; the DSP would write past the row.
  auto *output =
    MakeSentinelTensor(kNumberTypeFloat32, {geometry.batch, 5, geometry.out_w, geometry.out_c}, allocator_);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(weight, nullptr);
  ASSERT_NE(output, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                           schema::PrimitiveType_Conv2dTransposeFusion};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator({input, weight}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(kernel, nullptr);

  delete ctx;
  delete input;
  delete weight;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_FilterOfAnotherLayoutIsDeclined) {
  InitDSPRuntime();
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
  auto *input = MakeTensor(kNumberTypeFloat32, InputShape(geometry), 0, allocator_);
  // 2x2 over a 3x3 input with a stride of 1 gives 4 cells to a side.
  auto *output = MakeSentinelTensor(kNumberTypeFloat32, OutputShape(geometry), allocator_);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  // The filter of a transposed conv leads with the input channels; this one leads with the output ones.
  auto *weight = MakeTensor(kNumberTypeFloat32, {geometry.out_c, geometry.kernel_h, geometry.kernel_w, geometry.in_c},
                            3, allocator_);
  ASSERT_NE(weight, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                           schema::PrimitiveType_Conv2dTransposeFusion};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator({input, weight}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(kernel, nullptr);

  delete ctx;
  delete input;
  delete weight;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Conv2dTranspose, Conv2dTranspose_FilterDtypeMismatchIsDeclined) {
  InitDSPRuntime();
  const auto geometry = MakeGeometry();
  auto *input = MakeTensor(kNumberTypeFloat32, InputShape(geometry), 0, allocator_);
  auto *output = MakeSentinelTensor(kNumberTypeFloat32, OutputShape(geometry), allocator_);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  auto *weight = MakeTensor(kNumberTypeFloat16, FilterShape(geometry), 3, allocator_);
  ASSERT_NE(weight, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                           schema::PrimitiveType_Conv2dTransposeFusion};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator({input, weight}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(kernel, nullptr);

  delete ctx;
  delete input;
  delete weight;
  delete output;
  UninitDSPRuntime();
}

namespace {
Tensor *Issue43807MakeTensor(TypeId dtype, const std::vector<int> &shape) {
  return new Tensor(dtype, shape, NHWC, lite::Category::VAR);
}

template <class T>
T *Issue43807MakeParam(schema::PrimitiveType type) {
  auto *param = reinterpret_cast<T *>(calloc(1, sizeof(T)));
  if (param != nullptr) {
    param->op_parameter_.type_ = type;
  }
  return param;
}

}  // namespace

TEST_F(TestDSP_Conv2dTranspose, ZJ7578_Conv2dTransposeRejectsWrongBiasShape) {
  InitDSPRuntime();
  auto *input = Issue43807MakeTensor(kNumberTypeFloat32, {1, 4, 4, 2});
  auto *weight = Issue43807MakeTensor(kNumberTypeFloat32, {2, 3, 3, 3});
  auto *bias = Issue43807MakeTensor(kNumberTypeFloat32, {2});
  auto *output = Issue43807MakeTensor(kNumberTypeFloat32, {1, 6, 6, 3});
  auto *ctx = new lite::InnerContext;
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                           schema::PrimitiveType_Conv2dTransposeFusion};
  auto *param = Issue43807MakeParam<ConvParameter>(schema::PrimitiveType_Conv2dTransposeFusion);
  ASSERT_NE(param, nullptr);
  auto *kernel = KernelRegistry::GetInstance()->GetCreator(key)({input, weight, bias}, {output},
                                                                reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(kernel, nullptr);
  delete input;
  delete weight;
  delete bias;
  delete output;
  delete ctx;
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
