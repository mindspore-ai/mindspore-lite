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
#include <initializer_list>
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
// The gradient comes in as NHWC, the filter is [output channel, input channel of its group, kernel
// height, kernel width] the way the fp32 gradient kernel walks it, and the result is NHWC too.
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
// Small exact values, so the difference against the DSP comes from the accumulation order rather than
// from the way a half is stored.
constexpr float kValueStep = 0.5f;
constexpr int kValueCycle = 5;
constexpr int kValueMiddle = 2;
// The result buffer starts away from zero, so a DSP that adds into it instead of writing it shows up
// as a mismatch rather than as a read of whatever the allocator left behind.
constexpr float kSentinelValue = 1.0f;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;
// The batch the gradient of the declined case carries, one more than the tensors around it.
constexpr int kStrayBatch = 5;
// The filter is [output channel, input channel / group, kernel height, kernel width], so the dimension the
// incoming gradient's channels have to match is the second one.
constexpr size_t kFilterInChannelDim = 1;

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
  int pad_u;
  int pad_d;
  int pad_l;
  int pad_r;
  int dilation_h;
  int dilation_w;
  int group;
};

// The forward conv of the armc case: 4 batches over 4x4x4 into 2x2x4 with a 3x3 filter.
Geometry MakeGeometry() {
  auto geometry = Geometry();
  geometry.batch = 4;
  geometry.in_h = 4;
  geometry.in_w = 4;
  geometry.in_c = 4;
  geometry.out_h = 2;
  geometry.out_w = 2;
  geometry.out_c = 4;
  geometry.kernel_h = 3;
  geometry.kernel_w = 3;
  geometry.stride_h = 1;
  geometry.stride_w = 1;
  geometry.pad_u = 0;
  geometry.pad_d = 0;
  geometry.pad_l = 0;
  geometry.pad_r = 0;
  geometry.dilation_h = 1;
  geometry.dilation_w = 1;
  geometry.group = 1;
  return geometry;
}

std::vector<int> GradientShape(const Geometry &geometry) {
  return {geometry.batch, geometry.out_h, geometry.out_w, geometry.out_c};
}

std::vector<int> FilterShape(const Geometry &geometry) {
  return {geometry.out_c, geometry.in_c / geometry.group, geometry.kernel_h, geometry.kernel_w};
}

std::vector<int> InputShape(const Geometry &geometry) {
  return {geometry.batch, geometry.in_h, geometry.in_w, geometry.in_c};
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so it has to come from malloc.
ConvParameter *MakeConvParameter(const Geometry &geometry) {
  auto *param = reinterpret_cast<ConvParameter *>(malloc(sizeof(ConvParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(ConvParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_Conv2DBackpropInputFusion);
  param->kernel_h_ = geometry.kernel_h;
  param->kernel_w_ = geometry.kernel_w;
  param->stride_h_ = geometry.stride_h;
  param->stride_w_ = geometry.stride_w;
  param->pad_u_ = geometry.pad_u;
  param->pad_d_ = geometry.pad_d;
  param->pad_l_ = geometry.pad_l;
  param->pad_r_ = geometry.pad_r;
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

// Every window of the forward pass scatters its gradient back over the cells it read. Under a group, an
// output channel only reaches the input channels of its own group.
void ReferenceInputGrad(const std::vector<float> &dy, const std::vector<float> &weight, const Geometry &geometry,
                        std::vector<float> *dx) {
  const auto channels_per_group = geometry.in_c / geometry.group;
  const auto out_channels_per_group = geometry.out_c / geometry.group;
  for (int n = 0; n < geometry.batch; ++n) {
    for (int oh = 0; oh < geometry.out_h; ++oh) {
      for (int ow = 0; ow < geometry.out_w; ++ow) {
        for (int co = 0; co < geometry.out_c; ++co) {
          const auto dy_value =
            dy[static_cast<size_t>((n * geometry.out_h + oh) * geometry.out_w + ow) * geometry.out_c + co];
          const auto group_of_channel = co / out_channels_per_group;
          for (int kh = 0; kh < geometry.kernel_h; ++kh) {
            for (int kw = 0; kw < geometry.kernel_w; ++kw) {
              const int ih = oh * geometry.stride_h + kh * geometry.dilation_h - geometry.pad_u;
              const int iw = ow * geometry.stride_w + kw * geometry.dilation_w - geometry.pad_l;
              if (ih < 0 || ih >= geometry.in_h || iw < 0 || iw >= geometry.in_w) {
                continue;
              }
              for (int ci = 0; ci < channels_per_group; ++ci) {
                const auto weight_index = static_cast<size_t>(
                  ((co * channels_per_group + ci) * geometry.kernel_h + kh) * geometry.kernel_w + kw);
                const auto in_channel = group_of_channel * channels_per_group + ci;
                auto &target = dx->at(
                  static_cast<size_t>((n * geometry.in_h + ih) * geometry.in_w + iw) * geometry.in_c + in_channel);
                target += dy_value * weight[weight_index];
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

class TestDSP_Conv2DBackpropInput : public DSPCommonTest {
 public:
  // The three tensors of one geometry: the gradient of a forward conv, the filter it used, and the
  // result, which starts away from zero so that a DSP adding instead of writing cannot pass.
  void MakeOperands(TypeId dtype, const Geometry &geometry, lite::Tensor **dy, lite::Tensor **weight,
                    lite::Tensor **dx) {
    *dy = MakeTensor(dtype, GradientShape(geometry), 0, allocator_);
    *weight = MakeTensor(dtype, FilterShape(geometry), 3, allocator_);
    *dx = MakeSentinelTensor(dtype, InputShape(geometry), allocator_);
    ASSERT_NE(*dy, nullptr);
    ASSERT_NE(*weight, nullptr);
    ASSERT_NE(*dx, nullptr);
  }

  kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs,
                                   const std::vector<lite::Tensor *> &outputs, TypeId dtype, OpParameter *param,
                                   lite::InnerContext *ctx) {
    kernel::KernelKey desc = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Conv2DBackpropInputFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(desc);
    if (creator == nullptr) {
      return nullptr;
    }
    return creator(inputs, outputs, param, ctx, desc);
  }

  void ExpectCase(TypeId dtype, const Geometry &geometry, float tolerance) {
    InitDSPRuntime();
    lite::Tensor *dy = nullptr;
    lite::Tensor *weight = nullptr;
    lite::Tensor *dx = nullptr;
    MakeOperands(dtype, geometry, &dy, &weight, &dx);
    auto *param = MakeConvParameter(geometry);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *kernel = CreateKernel({dy, weight}, {dx}, dtype, reinterpret_cast<OpParameter *>(param), ctx);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = std::vector<float>(static_cast<size_t>(dx->ElementsNum()), 0.0f);
    ReferenceInputGrad(FloatValues(dy), FloatValues(weight), geometry, &expected);
    const auto bad_element = FirstOffendingElement(*dx, expected, tolerance);
    ASSERT_EQ(bad_element, expected.size()) << "input gradient element " << bad_element;

    delete kernel;
    delete ctx;
    delete dy;
    delete weight;
    delete dx;
    UninitDSPRuntime();
  }

  // A converted graph hands the shape of the forward input over beside the gradient and the filter, so the
  // kernel has to be selected for three inputs as well. The extents already sit in the tensor shapes, so the
  // result is checked exactly as in the two-input case.
  void ExpectCaseWithShapeInput(TypeId dtype, const Geometry &geometry, float tolerance) {
    InitDSPRuntime();
    lite::Tensor *dy = nullptr;
    lite::Tensor *weight = nullptr;
    lite::Tensor *dx = nullptr;
    MakeOperands(dtype, geometry, &dy, &weight, &dx);
    const auto dx_shape = InputShape(geometry);
    auto *shape =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(dx_shape.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(shape->MallocData(allocator_), lite::RET_OK);
    auto *shape_data = reinterpret_cast<int32_t *>(shape->MutableData());
    (void)std::copy(dx_shape.begin(), dx_shape.end(), shape_data);
    auto *param = MakeConvParameter(geometry);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *kernel = CreateKernel({dy, weight, shape}, {dx}, dtype, reinterpret_cast<OpParameter *>(param), ctx);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = std::vector<float>(static_cast<size_t>(dx->ElementsNum()), 0.0f);
    ReferenceInputGrad(FloatValues(dy), FloatValues(weight), geometry, &expected);
    const auto bad_element = FirstOffendingElement(*dx, expected, tolerance);
    ASSERT_EQ(bad_element, expected.size()) << "input gradient element " << bad_element;

    delete kernel;
    delete ctx;
    delete dy;
    delete weight;
    delete dx;
    delete shape;
    UninitDSPRuntime();
  }

  void ExpectDeclined(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                      TypeId dtype, OpParameter *param, lite::InnerContext *ctx) {
    auto *kernel = CreateKernel(inputs, outputs, dtype, param, ctx);
    EXPECT_EQ(kernel, nullptr);
  }
};

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp32) {
  ExpectCase(kNumberTypeFloat32, MakeGeometry(), kFp32ErrBound);
}

// A converted graph passes the shape of the forward input as a third tensor; a kernel that only accepted two
// inputs would never be chosen for it, so the three-input form is covered here.
TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp32_WithShapeInput) {
  ExpectCaseWithShapeInput(kNumberTypeFloat32, MakeGeometry(), kFp32ErrBound);
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp16) {
  // The reference accumulates in fp32, the way the armc half-precision case checks it.
  ExpectCase(kNumberTypeFloat16, MakeGeometry(), kFp16ErrBound);
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp32_StrideAndPad) {
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 5;
  geometry.in_w = 5;
  geometry.in_c = 3;
  geometry.out_h = 3;
  geometry.out_w = 3;
  geometry.out_c = 3;
  geometry.stride_h = 2;
  geometry.stride_w = 2;
  geometry.pad_u = 1;
  geometry.pad_d = 1;
  geometry.pad_l = 1;
  geometry.pad_r = 1;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp32_AsymmetricPad) {
  // Unequal pads on a row, so a kernel that takes pad_u for pad_d, or pad_l for pad_r, scatters the
  // gradient onto cells the forward pass never read.
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 4;
  geometry.in_w = 7;
  geometry.in_c = 2;
  geometry.out_h = 3;
  geometry.out_w = 10;
  geometry.out_c = 2;
  geometry.pad_u = 0;
  geometry.pad_d = 1;
  geometry.pad_l = 2;
  geometry.pad_r = 3;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp32_Dilated) {
  auto geometry = MakeGeometry();
  geometry.batch = 1;
  geometry.in_h = 6;
  geometry.in_w = 6;
  geometry.in_c = 2;
  geometry.out_h = 2;
  geometry.out_w = 2;
  geometry.out_c = 2;
  geometry.dilation_h = 2;
  geometry.dilation_w = 2;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_Fp32_Grouped) {
  auto geometry = MakeGeometry();
  geometry.batch = 2;
  geometry.in_h = 3;
  geometry.in_w = 3;
  geometry.in_c = 4;
  geometry.out_h = 2;
  geometry.out_w = 2;
  geometry.out_c = 4;
  geometry.kernel_h = 2;
  geometry.kernel_w = 2;
  geometry.group = 2;
  ExpectCase(kNumberTypeFloat32, geometry, kFp32ErrBound);
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_SamePadIsDeclined) {
  InitDSPRuntime();
  auto geometry = MakeGeometry();
  lite::Tensor *dy = nullptr;
  lite::Tensor *weight = nullptr;
  lite::Tensor *dx = nullptr;
  MakeOperands(kNumberTypeFloat32, geometry, &dy, &weight, &dx);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  // Pad_same takes its padding from a division the DSP cannot repeat, so the kernel has to decline it.
  param->pad_mode_ = Pad_same;
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  ExpectDeclined({dy, weight}, {dx}, kNumberTypeFloat32, reinterpret_cast<OpParameter *>(param), ctx);

  delete ctx;
  delete dy;
  delete weight;
  delete dx;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_ShortFilterIsDeclined) {
  InitDSPRuntime();
  const auto geometry = MakeGeometry();
  lite::Tensor *dy = nullptr;
  lite::Tensor *weight = nullptr;
  lite::Tensor *dx = nullptr;
  MakeOperands(kNumberTypeFloat32, geometry, &dy, &weight, &dx);
  // One input channel fewer than the filter has to carry for this conv.
  delete weight;
  auto shape = FilterShape(geometry);
  shape[kFilterInChannelDim] -= 1;
  weight = MakeTensor(kNumberTypeFloat32, shape, 3, allocator_);
  ASSERT_NE(weight, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  ExpectDeclined({dy, weight}, {dx}, kNumberTypeFloat32, reinterpret_cast<OpParameter *>(param), ctx);

  delete ctx;
  delete dy;
  delete weight;
  delete dx;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_FilterDtypeMismatchIsDeclined) {
  InitDSPRuntime();
  const auto geometry = MakeGeometry();
  lite::Tensor *dy = nullptr;
  lite::Tensor *weight = nullptr;
  lite::Tensor *dx = nullptr;
  MakeOperands(kNumberTypeFloat32, geometry, &dy, &weight, &dx);
  delete weight;
  weight = MakeTensor(kNumberTypeFloat16, FilterShape(geometry), 3, allocator_);
  ASSERT_NE(weight, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  ExpectDeclined({dy, weight}, {dx}, kNumberTypeFloat32, reinterpret_cast<OpParameter *>(param), ctx);

  delete ctx;
  delete dy;
  delete weight;
  delete dx;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_GradientBatchMismatchIsDeclined) {
  InitDSPRuntime();
  const auto geometry = MakeGeometry();
  lite::Tensor *dx = nullptr;
  lite::Tensor *weight = nullptr;
  auto *dy =
    MakeTensor(kNumberTypeFloat32, {kStrayBatch, geometry.out_h, geometry.out_w, geometry.out_c}, 0, allocator_);
  weight = MakeTensor(kNumberTypeFloat32, FilterShape(geometry), 3, allocator_);
  dx = MakeSentinelTensor(kNumberTypeFloat32, InputShape(geometry), allocator_);
  ASSERT_NE(dy, nullptr);
  ASSERT_NE(weight, nullptr);
  ASSERT_NE(dx, nullptr);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  ExpectDeclined({dy, weight}, {dx}, kNumberTypeFloat32, reinterpret_cast<OpParameter *>(param), ctx);

  delete ctx;
  delete dy;
  delete weight;
  delete dx;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Conv2DBackpropInput, Conv2DBackpropInput_ResizedGeometryIsRefusedAtRun) {
  InitDSPRuntime();
  const auto geometry = MakeGeometry();
  lite::Tensor *dy = nullptr;
  lite::Tensor *weight = nullptr;
  lite::Tensor *dx = nullptr;
  MakeOperands(kNumberTypeFloat32, geometry, &dy, &weight, &dx);
  auto *param = MakeConvParameter(geometry);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *kernel = CreateKernel({dy, weight}, {dx}, kNumberTypeFloat32, reinterpret_cast<OpParameter *>(param), ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
  ASSERT_EQ(kernel->Run(), lite::RET_OK);

  // A resize leaves CheckSpecs behind, so the sizes have to be read again before the next run.
  auto resized = GradientShape(geometry);
  resized[kHeightDim] = geometry.in_h;
  dy->set_shape(resized);
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  delete dy;
  delete weight;
  delete dx;
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
