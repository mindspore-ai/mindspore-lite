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
#include "nnacl_c/resize_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr size_t kRank = 4;
constexpr size_t kBatch = 0;
constexpr size_t kHeight = 1;
constexpr size_t kWidth = 2;
constexpr size_t kChannel = 3;
constexpr int kLinearMethod = static_cast<int>(schema::ResizeMethod_LINEAR);
constexpr int kNearestMethod = static_cast<int>(schema::ResizeMethod_NEAREST);
constexpr int kCubicMethod = static_cast<int>(schema::ResizeMethod_CUBIC);
constexpr int kAsymmetricMode = static_cast<int>(schema::CoordinateTransformMode_ASYMMETRIC);
constexpr int kAlignCornersMode = static_cast<int>(schema::CoordinateTransformMode_ALIGN_CORNERS);
constexpr int kHalfPixelMode = static_cast<int>(schema::CoordinateTransformMode_HALF_PIXEL);
// The schema enum stops at HALF_PIXEL, so 3 is a value a graph cannot carry here; the kernel still has to refuse it.
constexpr int kCropAndResizeMode = 3;
constexpr int kValueCycle = 31;
constexpr double kFp16ErrBound = 1e-2;
constexpr double kFp32ErrBound = 1e-4;

size_t ElementsOf(const std::vector<int> &shape) {
  size_t n = 1;
  for (int dim : shape) {
    n *= static_cast<size_t>(dim);
  }
  return n;
}

double ValueOf(size_t i) { return static_cast<double>(static_cast<int>(i % kValueCycle)); }

// Where an output coordinate lands in the input, by the mode the operator names.
double SourceCoordinate(int out_index, int in_length, int out_length, int mode) {
  if (mode == kAsymmetricMode) {
    const double scale = static_cast<double>(out_length) / static_cast<double>(in_length);
    return static_cast<double>(out_index) / scale;
  }
  if (mode == kAlignCornersMode) {
    // Both ends degenerate: with one row or column the two corners are the same coordinate, so 0/0 would be a NaN the
    // floor below turns into an undefined integer. The answer there is the single sample at 0.
    if (in_length == 1 || out_length == 1) {
      return 0.0;
    }
    const double scale = static_cast<double>(out_length - 1) / static_cast<double>(in_length - 1);
    return static_cast<double>(out_index) / scale;
  }
  const double scale = static_cast<double>(out_length) / static_cast<double>(in_length);
  const double actual = (static_cast<double>(out_index) + 0.5) / scale - 0.5;
  return actual > 0.0 ? actual : 0.0;
}

// The bilinear result NHWC addresses: the two rows and the two columns the coordinate falls between, weighted by
// the distance to the lower one.
double ReferenceAt(const std::vector<double> &input, const std::vector<int> &in_shape,
                   const std::vector<int> &out_shape, int mode, int n, int h, int w, int c) {
  const int in_h = in_shape[kHeight];
  const int in_w = in_shape[kWidth];
  const int channels = in_shape[kChannel];
  const double y = SourceCoordinate(h, in_h, out_shape[kHeight], mode);
  const double x = SourceCoordinate(w, in_w, out_shape[kWidth], mode);
  const int y0 = static_cast<int>(std::floor(y));
  const int x0 = static_cast<int>(std::floor(x));
  const int y1 = std::min(y0 + 1, in_h - 1);
  const int x1 = std::min(x0 + 1, in_w - 1);
  const double wy = y - static_cast<double>(y0);
  const double wx = x - static_cast<double>(x0);
  const auto at = [&](int row, int column) {
    return input[((static_cast<size_t>(n) * in_h + row) * in_w + column) * channels + c];
  };
  const double top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
  const double bottom = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
  return top * (1.0 - wy) + bottom * wy;
}

void Store(void *buf, size_t i, TypeId t, double v) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(v);
      break;
    default:
      ADD_FAILURE() << "resize test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

double Load(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    default:
      ADD_FAILURE() << "resize test: no value was stored for dtype " << static_cast<int>(t) << ".";
      return 0.0;
  }
}
}  // namespace

class TestDSP_Resize : public DSPCommonTest {
 public:
  void RunResizeCase(TypeId dtype, const std::vector<int> &in_shape, const std::vector<int> &out_shape, int method,
                     int mode) {
    InitDSPRuntime();
    const size_t in_n = ElementsOf(in_shape);
    const size_t out_n = ElementsOf(out_shape);
    std::vector<double> source(in_n);
    for (size_t i = 0; i < in_n; ++i) {
      source[i] = ValueOf(i);
    }
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = static_cast<ResizeParameter *>(malloc(sizeof(ResizeParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(ResizeParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Resize;
    param->method_ = method;
    param->coordinate_transform_mode_ = mode;
    param->new_height_ = out_shape[kHeight];
    param->new_width_ = out_shape[kWidth];
    param->cubic_coeff_ = -0.75f;

    auto *input = new lite::Tensor(dtype, in_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    for (size_t i = 0; i < in_n; ++i) {
      Store(input->MutableData(), i, dtype, source[i]);
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    std::memset(output->MutableData(), 0, out_n * lite::DataTypeSize(dtype));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Resize};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const double err = dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
    for (int n = 0; n < out_shape[kBatch]; ++n) {
      for (int h = 0; h < out_shape[kHeight]; ++h) {
        for (int w = 0; w < out_shape[kWidth]; ++w) {
          for (int c = 0; c < out_shape[kChannel]; ++c) {
            const size_t index =
              ((static_cast<size_t>(n) * out_shape[kHeight] + h) * out_shape[kWidth] + w) * out_shape[kChannel] + c;
            ASSERT_NEAR(Load(output->data(), index, dtype), ReferenceAt(source, in_shape, out_shape, mode, n, h, w, c),
                        err)
              << "resize differs at (" << n << ", " << h << ", " << w << ", " << c << ")";
          }
        }
      }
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

  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Resize};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description or an attribute the kernel turns down.
  void ExpectRejected(const std::vector<int> &in_shape, const std::vector<int> &out_shape, int method, int mode,
                      bool preserve_ratio, mindspore::Format format = mindspore::NHWC) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(kNumberTypeFloat32, in_shape, format, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(kNumberTypeFloat32, out_shape, format, lite::Category::CONST_TENSOR)};
    auto *param = static_cast<ResizeParameter *>(malloc(sizeof(ResizeParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(ResizeParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Resize;
    param->method_ = method;
    param->coordinate_transform_mode_ = mode;
    param->preserve_aspect_ratio_ = preserve_ratio;
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Resize};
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
};

// Two rows and two columns widened four times over: every weight is a half, so the expected values are exact.
TEST_F(TestDSP_Resize, Fp32Asymmetric) {
  RunResizeCase(kNumberTypeFloat32, {1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kAsymmetricMode);
}
TEST_F(TestDSP_Resize, Fp16Asymmetric) {
  RunResizeCase(kNumberTypeFloat16, {1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kAsymmetricMode);
}
TEST_F(TestDSP_Resize, Fp32HalfPixel) {
  RunResizeCase(kNumberTypeFloat32, {1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kHalfPixelMode);
}
TEST_F(TestDSP_Resize, Fp32AlignCorners) {
  RunResizeCase(kNumberTypeFloat32, {1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kAlignCornersMode);
}
// Shrinking reads the same weights in the other direction.
TEST_F(TestDSP_Resize, Fp32Downsample) {
  RunResizeCase(kNumberTypeFloat32, {1, 4, 4, 1}, {1, 2, 2, 1}, kLinearMethod, kAsymmetricMode);
}
// Two channels, so a kernel that stepped over one of them cannot pass.
TEST_F(TestDSP_Resize, Fp32TwoChannels) {
  RunResizeCase(kNumberTypeFloat32, {1, 2, 3, 2}, {1, 4, 6, 2}, kLinearMethod, kAsymmetricMode);
}

TEST_F(TestDSP_Resize, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
// The armc wrapper prepares no nearest line buffers, and the shipped fp16 bicubic kernel is known to be wrong, so
// both methods stay on the CPU.
TEST_F(TestDSP_Resize, NearestIsRejected) {
  ExpectRejected({1, 2, 2, 1}, {1, 4, 4, 1}, kNearestMethod, kAsymmetricMode, false);
}
TEST_F(TestDSP_Resize, CubicIsRejected) {
  ExpectRejected({1, 2, 2, 1}, {1, 4, 4, 1}, kCubicMethod, kAsymmetricMode, false);
}
TEST_F(TestDSP_Resize, CropAndResizeModeIsRejected) {
  ExpectRejected({1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kCropAndResizeMode, false);
}
TEST_F(TestDSP_Resize, PreserveRatioIsRejected) {
  ExpectRejected({1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kAsymmetricMode, true);
}
TEST_F(TestDSP_Resize, RankThreeIsRejected) {
  ExpectRejected({2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kAsymmetricMode, false);
}
TEST_F(TestDSP_Resize, ChannelDiffersIsRejected) {
  ExpectRejected({1, 2, 2, 1}, {1, 4, 4, 2}, kLinearMethod, kAsymmetricMode, false);
}
// The device walks the four NHWC axes; an NCHW tensor would have its channel taken for a row and interpolated along
// the wrong axis, so the layout is part of the contract.
TEST_F(TestDSP_Resize, NonNhwcIsRejected) {
  ExpectRejected({1, 2, 2, 1}, {1, 4, 4, 1}, kLinearMethod, kAsymmetricMode, false, mindspore::NCHW);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
