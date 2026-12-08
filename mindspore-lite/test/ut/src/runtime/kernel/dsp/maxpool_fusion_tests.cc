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
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/pooling_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// A picture of two channels: two samples of four rows of four positions, the axis the device walks last.
constexpr int kBatch = 1;
constexpr int kHeight = 4;
constexpr int kWidth = 4;
constexpr int kChannel = 2;
constexpr int kLength = kBatch * kHeight * kWidth * kChannel;
constexpr int kWindow = 2;
constexpr int kStride = 2;
constexpr int kNoPad = 0;
constexpr int kPad = 1;
// The values change along every axis, so a window taken from the neighbour position cannot come out right.
constexpr int kValueCycle = 13;
constexpr int kValueMiddle = 6;
constexpr float kValueStep = 0.5f;
constexpr int kValueStride = 7;
// The pool that clips: nothing below zero and nothing above six, which is what a fused ReLU6 asks for.
constexpr float kRelu6UpperBound = 6.0f;
// The activations walk [-3, 3] at scale one, which never reaches the upper bound; the case that tests that bound runs
// them three times wide, into [-9, 9], so windows cross both ends of [0, 6].
constexpr float kRelu6InputScale = 3.0f;
// A global pool reduces the whole plane and steps by one, whatever the parameter carries.
constexpr int kGlobalStride = 1;
// A window taller than the plane, with a stride that truncates the negative span to an output of one.
constexpr int kWideWindow = 6;
constexpr int kWideStride = 3;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-2f;

float ActivationValue(int64_t index) {
  return static_cast<float>((index * kValueStride) % kValueCycle - kValueMiddle) * kValueStep;
}
}  // namespace

class TestDSP_MaxPoolFusion : public DSPCommonTest {
 public:
  // One pool: every output element is read against the largest activation its window covers. A global pool is named by
  // `global`, and its window and stride are left out of the parameter as a global pool ignores them.
  void RunPoolCase(TypeId dtype, int pad, ActType act, const std::vector<int> &out_shape, float tolerance,
                   bool global = false, float value_scale = 1.0f) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<PoolingParameter *>(malloc(sizeof(PoolingParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(PoolingParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_MaxPoolFusion;
    param->pool_mode_ = PoolMode_MaxPool;
    param->pad_mode_ = Pad_pad;
    param->act_type_ = act;
    param->global_ = global;
    param->window_h_ = global ? 0 : kWindow;
    param->window_w_ = global ? 0 : kWindow;
    param->stride_h_ = global ? 0 : kStride;
    param->stride_w_ = global ? 0 : kStride;
    param->pad_u_ = pad;
    param->pad_d_ = pad;
    param->pad_l_ = pad;
    param->pad_r_ = pad;

    // The window and the stride the device walks with: a global pool takes the whole plane and steps by one.
    const int window_h = global ? kHeight : kWindow;
    const int window_w = global ? kWidth : kWindow;
    const int stride = global ? kGlobalStride : kStride;

    const std::vector<int> shape = {kBatch, kHeight, kWidth, kChannel};
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < kLength; ++i) {
      StoreValue(input, i, dtype, ActivationValue(i) * value_scale);
    }
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MaxPoolFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float lower = (act == ActType_No) ? -FLT_MAX : 0.0f;
    const float upper = (act == ActType_Relu6) ? kRelu6UpperBound : FLT_MAX;
    const int out_h = out_shape[1];
    const int out_w = out_shape[2];
    for (int oh = 0; oh < out_h; ++oh) {
      for (int ow = 0; ow < out_w; ++ow) {
        for (int channel = 0; channel < kChannel; ++channel) {
          float window_max = -FLT_MAX;
          for (int wh = 0; wh < window_h; ++wh) {
            for (int ww = 0; ww < window_w; ++ww) {
              const int in_h = oh * stride - pad + wh;
              const int in_w = ow * stride - pad + ww;
              if (in_h >= 0 && in_h < kHeight && in_w >= 0 && in_w < kWidth) {
                window_max =
                  std::max(window_max, LoadValue(input, ((in_h * kWidth) + in_w) * kChannel + channel, dtype));
              }
            }
          }
          const float expected = std::min(std::max(window_max, lower), upper);
          const float got = LoadValue(output, ((oh * out_w) + ow) * kChannel + channel, dtype);
          ASSERT_LE(std::fabs(got - expected), tolerance)
            << "max_pool_fusion differs at " << oh << "," << ow << "," << channel;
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

  // A description the kernel turns down. The tensors are built as the case names them and never filled.
  void ExpectRejected(TypeId dtype, PadType pad_mode, int pad_u, int pad_d, const std::vector<int> &out_shape,
                      int window = kWindow, int stride = kStride) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<PoolingParameter *>(malloc(sizeof(PoolingParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(PoolingParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_MaxPoolFusion;
    param->pool_mode_ = PoolMode_MaxPool;
    param->pad_mode_ = pad_mode;
    param->act_type_ = ActType_No;
    param->window_h_ = window;
    param->window_w_ = window;
    param->stride_h_ = stride;
    param->stride_w_ = stride;
    param->pad_u_ = pad_u;
    param->pad_d_ = pad_d;
    param->pad_l_ = pad_u;
    param->pad_r_ = pad_d;

    inputs.push_back(new lite::Tensor(dtype, {kBatch, kHeight, kWidth, kChannel}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MaxPoolFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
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

TEST_F(TestDSP_MaxPoolFusion, Fp32) {
  RunPoolCase(kNumberTypeFloat32, kNoPad, ActType_No, {kBatch, 2, 2, kChannel}, kFp32ErrBound);
}
TEST_F(TestDSP_MaxPoolFusion, Fp16) {
  RunPoolCase(kNumberTypeFloat16, kNoPad, ActType_No, {kBatch, 2, 2, kChannel}, kFp16ErrBound);
}
// A pool that pads by one reads windows that hang over the plane, and the positions outside it have to be skipped
// rather than read from the neighbour.
TEST_F(TestDSP_MaxPoolFusion, Fp32Padded) {
  RunPoolCase(kNumberTypeFloat32, kPad, ActType_No, {kBatch, 3, 3, kChannel}, kFp32ErrBound);
}
// The fused ReLU6 clips the maximum into [0, 6]: the activations run three times wide, so windows cross both ends of
// that interval and a clip that was dropped would move them.
TEST_F(TestDSP_MaxPoolFusion, Fp32Relu6) {
  RunPoolCase(kNumberTypeFloat32, kNoPad, ActType_Relu6, {kBatch, 2, 2, kChannel}, kFp32ErrBound, false,
              kRelu6InputScale);
}
// A global pool reduces the whole plane: the window comes from the input and the stride is one, whatever the parameter
// carries.
TEST_F(TestDSP_MaxPoolFusion, Fp32Global) {
  RunPoolCase(kNumberTypeFloat32, kNoPad, ActType_No, {kBatch, 1, 1, kChannel}, kFp32ErrBound, true);
}
// A same pool derives its padding at run time, which the device cannot be told as a pair of numbers.
TEST_F(TestDSP_MaxPoolFusion, SamePadIsRejected) {
  ExpectRejected(kNumberTypeFloat32, Pad_same, kNoPad, kNoPad, {kBatch, 2, 2, kChannel});
}
// The device applies one padding pair to both edges of an axis.
TEST_F(TestDSP_MaxPoolFusion, AsymmetricPadIsRejected) {
  ExpectRejected(kNumberTypeFloat32, Pad_pad, kPad, kNoPad, {kBatch, 2, 2, kChannel});
}
// A window taller than the plane has nothing to pool. The span is negative, and truncating the division towards zero
// would have turned it into an output of one.
TEST_F(TestDSP_MaxPoolFusion, WindowTallerThanPlaneIsRejected) {
  ExpectRejected(kNumberTypeFloat32, Pad_pad, kNoPad, kNoPad, {kBatch, 1, 1, kChannel}, kWideWindow, kWideStride);
}
// The window and the plane give the output shape, so a tensor of another shape is not the result.
TEST_F(TestDSP_MaxPoolFusion, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, Pad_pad, kNoPad, kNoPad, {kBatch, 3, 3, kChannel});
}
// A width the registry holds nothing for: the operator is left to the CPU rather than run wrong on the device.
TEST_F(TestDSP_MaxPoolFusion, Fp64IsRejected) {
  InitDSPRuntime();
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat64, NHWC, schema::PrimitiveType_MaxPoolFusion};
  EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
  delete ctx;
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
