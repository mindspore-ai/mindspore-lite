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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/fp32_grad/resize_grad_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kBatch = 1;
constexpr int kChannel = 1;
constexpr int kChannelMulti = 2;
constexpr int kInH = 4;
constexpr int kInW = 4;
constexpr int kOutH = 6;
constexpr int kOutW = 6;
constexpr float kTolFp32Nearest = 1e-4f;
constexpr float kTolFp32Bilinear = 1e-3f;
constexpr float kTolFp16 = 5e-2f;

OpParameter *CreateParam(bool align_corners, schema::ResizeMethod method) {
  auto *param = reinterpret_cast<ResizeGradParameter *>(malloc(sizeof(ResizeGradParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(ResizeGradParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_ResizeGrad;
  param->align_corners_ = align_corners;
  param->method = static_cast<int>(method);
  return reinterpret_cast<OpParameter *>(param);
}

float Scaling(int in_size, int out_size, bool align_corners) {
  return (align_corners && out_size > 1) ? static_cast<float>(in_size - 1) / static_cast<float>(out_size - 1)
                                         : static_cast<float>(in_size) / static_cast<float>(out_size);
}

// NHWC layout: index = ((y * width + x) * channel + c).
void ComputeReference(const std::vector<float> &in, std::vector<float> *out, int in_h, int in_w, int out_h, int out_w,
                      int channel, bool align_corners, bool bilinear, float height_scale, float width_scale) {
  out->assign(static_cast<size_t>(out_h) * out_w * channel, 0.0f);
  for (int y = 0; y < in_h; ++y) {
    for (int x = 0; x < in_w; ++x) {
      for (int c = 0; c < channel; ++c) {
        const size_t in_idx = (static_cast<size_t>(y) * in_w + x) * channel + c;
        const float val = in[in_idx];
        if (!bilinear) {
          const float sy = y * height_scale;
          const float sx = x * width_scale;
          int oy = align_corners ? static_cast<int>(std::round(sy)) : static_cast<int>(std::floor(sy));
          int ox = align_corners ? static_cast<int>(std::round(sx)) : static_cast<int>(std::floor(sx));
          oy = std::max(0, std::min(oy, out_h - 1));
          ox = std::max(0, std::min(ox, out_w - 1));
          (*out)[(static_cast<size_t>(oy) * out_w + ox) * channel + c] += val;
        } else {
          const float in_yf = y * height_scale;
          const float in_xf = x * width_scale;
          const int top_y = std::max(0, static_cast<int>(std::floor(in_yf)));
          const int bottom_y = std::min(out_h - 1, static_cast<int>(std::ceil(in_yf)));
          const int left_x = std::max(0, static_cast<int>(std::floor(in_xf)));
          const int right_x = std::min(out_w - 1, static_cast<int>(std::ceil(in_xf)));
          const int floor_y = static_cast<int>(std::floor(in_yf));
          const int floor_x = static_cast<int>(std::floor(in_xf));
          const float y_lerp = in_yf - floor_y;
          const float x_lerp = in_xf - floor_x;
          const float inv_y = 1.0f - y_lerp;
          const float inv_x = 1.0f - x_lerp;
          (*out)[(static_cast<size_t>(top_y) * out_w + left_x) * channel + c] += val * inv_y * inv_x;
          (*out)[(static_cast<size_t>(top_y) * out_w + right_x) * channel + c] += val * inv_y * x_lerp;
          (*out)[(static_cast<size_t>(bottom_y) * out_w + left_x) * channel + c] += val * y_lerp * inv_x;
          (*out)[(static_cast<size_t>(bottom_y) * out_w + right_x) * channel + c] += val * y_lerp * x_lerp;
        }
      }
    }
  }
}

void StoreValues(void *data, TypeId dtype, size_t count, const std::vector<float> &values) {
  for (size_t i = 0; i < count; ++i) {
    if (dtype == kNumberTypeFloat16) {
      reinterpret_cast<uint16_t *>(data)[i] = Fp32ToFp16(values[i]);
    } else {
      reinterpret_cast<float *>(data)[i] = values[i];
    }
  }
}

void FillInput(void *data, TypeId dtype, int count, int channel) {
  std::vector<float> values(count);
  for (int i = 0; i < count; ++i) {
    // Distinct sign per channel to expose NHWC/NCHW confusion.
    values[i] = static_cast<float>((i / channel) % 9 + 1) * (i % channel == 0 ? 1.0f : -1.0f) * 0.5f;
  }
  StoreValues(data, dtype, count, values);
}

float ReadValue(const void *data, TypeId dtype, int index) {
  return dtype == kNumberTypeFloat16 ? Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index])
                                     : reinterpret_cast<const float *>(data)[index];
}
}  // namespace

class TestDSP_ResizeGrad : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, bool align_corners, bool bilinear, int channel = kChannel, int in_h = kInH,
               int in_w = kInW, int out_h = kOutH, int out_w = kOutW) {
    InitDSPRuntime();
    const schema::ResizeMethod method = bilinear ? schema::ResizeMethod_LINEAR : schema::ResizeMethod_NEAREST;
    auto *param = CreateParam(align_corners, method);
    ASSERT_NE(param, nullptr);

    auto *input = new lite::Tensor(dtype, {kBatch, in_h, in_w, channel}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *shape_tensor = new lite::Tensor(kNumberTypeInt32, {2}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output =
      new lite::Tensor(dtype, {kBatch, out_h, out_w, channel}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = out_h;
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[1] = out_w;
    FillInput(input->MutableData(), dtype, kBatch * in_h * in_w * channel, channel);
    // Prefill output with garbage so a kernel that relies on caller zeroing would fail.
    std::vector<float> dirty(static_cast<size_t>(kBatch) * out_h * out_w * channel);
    for (size_t i = 0; i < dirty.size(); ++i) {
      dirty[i] = static_cast<float>(i % 13 + 1);
    }
    StoreValues(output->MutableData(), dtype, dirty.size(), dirty);

    const float height_scale = Scaling(out_h, in_h, align_corners);
    const float width_scale = Scaling(out_w, in_w, align_corners);
    std::vector<float> in_values(in_h * in_w * channel);
    for (int i = 0; i < in_h * in_w * channel; ++i) {
      in_values[i] = ReadValue(input->MutableData(), dtype, i);
    }
    std::vector<float> expected;
    ComputeReference(in_values, &expected, in_h, in_w, out_h, out_w, channel, align_corners, bilinear, height_scale,
                     width_scale);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ResizeGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape_tensor}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : (bilinear ? kTolFp32Bilinear : kTolFp32Nearest);
    for (size_t i = 0; i < expected.size(); ++i) {
      const float want = dtype == kNumberTypeFloat16 ? Fp16ToFp32(Fp32ToFp16(expected[i])) : expected[i];
      EXPECT_LE(std::fabs(ReadValue(output->MutableData(), dtype, static_cast<int>(i)) - want), tol) << "i=" << i;
    }

    delete kernel;
    delete input;
    delete shape_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  // Static shape: CheckSpecs rejects at creator. Dynamic shape (-1): creator skips CheckSpecs, Run must reject.
  void ExpectRejected(schema::ResizeMethod method, bool dynamic_shape, TypeId output_dtype) {
    InitDSPRuntime();
    auto *param = CreateParam(false, method);
    ASSERT_NE(param, nullptr);
    auto *input = new lite::Tensor(kNumberTypeFloat32, {kBatch, kInH, kInW, kChannel}, mindspore::NHWC,
                                   lite::Category::CONST_TENSOR);
    auto *shape_tensor = new lite::Tensor(kNumberTypeInt32, {2}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output =
      new lite::Tensor(output_dtype, {kBatch, kOutH, kOutW, kChannel}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, shape_tensor->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[0] = kOutH;
    reinterpret_cast<int32_t *>(shape_tensor->MutableData())[1] = kOutW;
    if (dynamic_shape) {
      output->set_shape({kBatch, -1, kOutW, kChannel});
    }
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_ResizeGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape_tensor}, {output}, param, ctx, key);
    if (dynamic_shape) {
      ASSERT_NE(kernel, nullptr);
      EXPECT_NE(kernel->Run(), lite::RET_OK);
    } else {
      EXPECT_EQ(kernel, nullptr);
    }

    delete kernel;
    delete input;
    delete shape_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_Nearest) { RunCase(kNumberTypeFloat32, false, false); }
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_NearestAlign) { RunCase(kNumberTypeFloat32, true, false); }
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_Bilinear) { RunCase(kNumberTypeFloat32, false, true); }
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_BilinearAlign) { RunCase(kNumberTypeFloat32, true, true); }
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp16_Nearest) { RunCase(kNumberTypeFloat16, false, false); }
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp16_Bilinear) { RunCase(kNumberTypeFloat16, false, true); }
// channel=2 exercises the NHWC format mapping; channel=1 would not distinguish NHWC from NCHW.
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_Nearest_Channel2) {
  RunCase(kNumberTypeFloat32, false, false, kChannelMulti);
}
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_Bilinear_Channel2) {
  RunCase(kNumberTypeFloat32, false, true, kChannelMulti);
}
// Production direction: resize down (input larger than output), scale <= 1.
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_Nearest_Downscale) {
  RunCase(kNumberTypeFloat32, false, false, kChannel, 6, 6, 4, 4);
}
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Fp32_Bilinear_Downscale) {
  RunCase(kNumberTypeFloat32, false, true, kChannel, 6, 6, 4, 4);
}
TEST_F(TestDSP_ResizeGrad, ResizeGrad_Cubic_CreatorRejected) {
  ExpectRejected(schema::ResizeMethod_CUBIC, false, kNumberTypeFloat32);
}
TEST_F(TestDSP_ResizeGrad, ResizeGrad_DynamicShapeCubicRejected) {
  ExpectRejected(schema::ResizeMethod_CUBIC, true, kNumberTypeFloat32);
}
TEST_F(TestDSP_ResizeGrad, ResizeGrad_DynamicShapeDtypeMismatchRejected) {
  ExpectRejected(schema::ResizeMethod_NEAREST, true, kNumberTypeFloat16);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
