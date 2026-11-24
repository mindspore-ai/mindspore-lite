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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/pooling_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
// NHWC for both the input and the pooled output.
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
constexpr float kValueStep = 0.5f;
constexpr int kValueCycle = 5;
constexpr int kValueMiddle = 2;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;
// An activation type the kernel has no clip for, used by the case that checks such a graph falls back.
constexpr int kUnknownActType = 99;
// The bound Relu6 asks for, and the width the input has to run at for a window mean to reach it: the values
// the generator lays down average out at just under two fifths of their peak, so a peak below 16 leaves the
// upper bound untouched by every case that means to test it.
constexpr float kRelu6Clip = 6.0f;
constexpr float kWideInputScale = 24.0f;
}  // namespace

class TestDSP_AvgPoolFusion : public DSPCommonTest {};

namespace {
// Values in [-scale, scale] on a small exact grid, so the difference against the DSP comes from the addition
// order rather than from how the input was represented. A case that wants its window means to reach an
// activation bound asks for a wider scale; the rest stay on the unit grid.
lite::Tensor *MakePoolTensor(TypeId dtype, const std::vector<int> &shape, int seed,
                             const std::shared_ptr<DSPAllocator> &allocator, float scale = 1.0f) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  if (dtype == kNumberTypeFloat32) {
    auto *float_data = reinterpret_cast<float *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      float_data[i] =
        static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) * kValueStep * scale;
    }
  } else {
    auto *half_data = reinterpret_cast<uint16_t *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      const auto value =
        static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) * kValueStep * scale;
      half_data[i] = Fp32ToFp16(value);
    }
  }
  return tensor;
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc
// rather than new.
PoolingParameter *MakePoolingParameter(int window_h, int window_w, int stride_h, int stride_w, int pad_u, int pad_d,
                                       int pad_l, int pad_r, ActType act_type, bool global, RoundType round_type) {
  auto *param = static_cast<PoolingParameter *>(malloc(sizeof(PoolingParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(PoolingParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_AvgPoolFusion);
  param->pool_mode_ = PoolMode_AvgPool;
  param->round_type_ = round_type;
  param->pad_mode_ = Pad_pad;
  param->act_type_ = act_type;
  param->global_ = global;
  param->window_h_ = window_h;
  param->window_w_ = window_w;
  param->stride_h_ = stride_h;
  param->stride_w_ = stride_w;
  param->pad_u_ = pad_u;
  param->pad_d_ = pad_d;
  param->pad_l_ = pad_l;
  param->pad_r_ = pad_r;
  return param;
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype, PoolingParameter *param, lite::InnerContext *ctx) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_AvgPoolFusion};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    free(param);
    return nullptr;
  }
  return creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
}

std::vector<float> FloatValues(const lite::Tensor *tensor) {
  std::vector<float> values(static_cast<size_t>(tensor->ElementsNum()), 0.0f);
  if (tensor->data_type() == kNumberTypeFloat16) {
    auto *data = reinterpret_cast<const uint16_t *>(tensor->data());
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = Fp16ToFp32(data[i]);
    }
    return values;
  }
  auto *data = reinterpret_cast<const float *>(tensor->data());
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = data[i];
  }
  return values;
}

// out[n, oh, ow, c] is the mean of the window that starts at (oh * stride_h, ow * stride_w), clipped into
// [lower, upper]. The kernel only ever runs without padding, so every window lies inside the input and
// the divisor is the whole window.
void ReferenceAvgPool(const std::vector<float> &in_values, std::vector<float> *out_values,
                      const std::vector<int> &in_shape, const std::vector<int> &out_shape, int window_h, int window_w,
                      int stride_h, int stride_w, float lower, float upper) {
  const int batch = in_shape[kBatchDim];
  const int in_h = in_shape[kHeightDim];
  const int in_w = in_shape[kWidthDim];
  const int channel = in_shape[kChannelDim];
  const int out_h = out_shape[kHeightDim];
  const int out_w = out_shape[kWidthDim];
  const auto window_size = static_cast<float>(window_h * window_w);
  for (int n = 0; n < batch; ++n) {
    for (int oh = 0; oh < out_h; ++oh) {
      for (int ow = 0; ow < out_w; ++ow) {
        for (int c = 0; c < channel; ++c) {
          float sum = 0.0f;
          for (int wh = 0; wh < window_h; ++wh) {
            const int ih = oh * stride_h + wh;
            for (int ww = 0; ww < window_w; ++ww) {
              const int iw = ow * stride_w + ww;
              const size_t index = ((static_cast<size_t>(n) * in_h + ih) * in_w + iw) * channel + c;
              sum += in_values[index];
            }
          }
          auto mean = sum / window_size;
          if (mean < lower) {
            mean = lower;
          }
          if (mean > upper) {
            mean = upper;
          }
          const size_t out_index = ((static_cast<size_t>(n) * out_h + oh) * out_w + ow) * channel + c;
          (*out_values)[out_index] = mean;
        }
      }
    }
  }
}

bool MatchesPool(const lite::Tensor *output, const std::vector<float> &expected, float tolerance, int *bad_index,
                 float *got_value, float *wanted_value) {
  const auto got = FloatValues(output);
  for (size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(got[i] - expected[i]) > tolerance) {
      *bad_index = static_cast<int>(i);
      *got_value = got[i];
      *wanted_value = expected[i];
      return false;
    }
  }
  return true;
}

// Every case hands the parameter and the reference the same named values, so an argument that the DSP
// takes in a different order cannot hide behind a symmetric default.
struct PoolCase {
  int window_h;
  int window_w;
  int stride_h;
  int stride_w;
  ActType act_type;
  float lower;
  float upper;
  bool global;
  RoundType round_type;
  // How wide the input values run. A case about a bound has to put its data where the bound bites.
  float input_scale = 1.0f;
};

// Pools the input the way the reference understands the same geometry and compares it element by element
// against what the device wrote. The reference is handed back to a case that wants to say something about it.
void VerifyAgainstReference(const lite::Tensor *input, const lite::Tensor *output, const std::vector<int> &in_shape,
                            const std::vector<int> &out_shape, const PoolCase &pool_case, float tolerance,
                            std::vector<float> *reference = nullptr) {
  std::vector<float> expected(static_cast<size_t>(output->ElementsNum()), 0.0f);
  // A global pool reduces the whole plane, so the window the kernel hands the device is the input itself
  // rather than the placeholder the graph carries.
  const int reference_window_h = pool_case.global ? in_shape[kHeightDim] : pool_case.window_h;
  const int reference_window_w = pool_case.global ? in_shape[kWidthDim] : pool_case.window_w;
  ReferenceAvgPool(FloatValues(input), &expected, in_shape, out_shape, reference_window_h, reference_window_w,
                   pool_case.stride_h, pool_case.stride_w, pool_case.lower, pool_case.upper);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesPool(output, expected, tolerance, &bad_index, &got_value, &wanted_value))
    << "output element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;
  if (reference != nullptr) {
    reference->swap(expected);
  }
}

// Counts the reference values that sit exactly on a bound, so a case about that bound can insist its own data
// reached it rather than pass on numbers no clip ever took part in.
int CountReferenceValuesAt(const std::vector<float> &reference, float bound) {
  return static_cast<int>(
    std::count_if(reference.begin(), reference.end(), [bound](float value) { return value == bound; }));
}

void RunPoolCase(const std::shared_ptr<DSPAllocator> &allocator, TypeId dtype, const std::vector<int> &in_shape,
                 const std::vector<int> &out_shape, const PoolCase &pool_case, float tolerance, int seed,
                 std::vector<float> *reference = nullptr) {
  auto *input = MakePoolTensor(dtype, in_shape, seed, allocator, pool_case.input_scale);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());

  auto *param = MakePoolingParameter(pool_case.window_h, pool_case.window_w, pool_case.stride_h, pool_case.stride_w, 0,
                                     0, 0, 0, pool_case.act_type, pool_case.global, pool_case.round_type);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  VerifyAgainstReference(input, output, in_shape, out_shape, pool_case, tolerance, reference);

  delete kernel;
  delete ctx;
  delete input;
  delete output;
}
}  // namespace

TEST_F(TestDSP_AvgPoolFusion, Fp32_Window2x2Stride2) {
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> out_shape = {1, 2, 2, 2};
  const PoolCase pool_case = {2, 2, 2, 2, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 0);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp16_Window2x2Stride2) {
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> out_shape = {1, 2, 2, 2};
  const PoolCase pool_case = {2, 2, 2, 2, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat16, in_shape, out_shape, pool_case, kFp16ErrBound, 0);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_BatchAndOverlappingWindow) {
  // A 4x4 window stepping by 2 overlaps every neighbour, and a second batch element checks the plane
  // offset. 6 = (2 - 1) * 2 + 4, so the windows tile the plane exactly.
  InitDSPRuntime();
  const std::vector<int> in_shape = {2, 6, 6, 2};
  const std::vector<int> out_shape = {2, 2, 2, 2};
  const PoolCase pool_case = {4, 4, 2, 2, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 3);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_ThreeChannels) {
  // Three channels is not a vector lane count, so the channel offsets in the windowed sums have no
  // round stride to hide behind.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 3};
  const std::vector<int> out_shape = {1, 2, 2, 3};
  const PoolCase pool_case = {2, 2, 2, 2, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 2);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_Global) {
  // With global set the window becomes the input, so one mean per channel comes out.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 3};
  const std::vector<int> out_shape = {1, 1, 1, 3};
  const PoolCase pool_case = {1, 1, 1, 1, ActType_No, -FLT_MAX, FLT_MAX, true, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 1);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_GlobalFourChannels) {
  // The same global reduction with a channel count that fills a vector, to tell a global-pool problem
  // from a channel-stride problem.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 4};
  const std::vector<int> out_shape = {1, 1, 1, 4};
  const PoolCase pool_case = {1, 1, 1, 1, ActType_No, -FLT_MAX, FLT_MAX, true, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 1);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_WholePlaneWithoutGlobal) {
  // The same geometry the global cases reach, asked for the ordinary way: one window covering the plane.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> out_shape = {1, 1, 1, 2};
  const PoolCase pool_case = {4, 4, 4, 4, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 1);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_ReluClipAtZero) {
  // Some of the window means here are negative, so a kernel that drops the lower bound would agree with
  // its own unclipped result yet disagree with this reference.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> out_shape = {1, 2, 2, 2};
  const PoolCase pool_case = {2, 2, 2, 2, ActType_Relu, 0.0f, FLT_MAX, false, RoundType_Floor};
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 2);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_Relu6ClipAtSix) {
  // The window means on the unit grid top out just under two fifths of the peak, so at scale 1 the upper bound
  // sits beyond every value this case could produce and a dropped clip would go unnoticed. Running the input
  // 24 times wide brings the means to 9, -9, -3 and 3: three elements against the upper bound, four against
  // the lower one, one left alone. Take the upper bound away and three of these eight outputs move by 3.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> out_shape = {1, 2, 2, 2};
  const PoolCase pool_case = {2, 2, 2, 2, ActType_Relu6, 0.0f, kRelu6Clip, false, RoundType_Floor, kWideInputScale};
  std::vector<float> reference;
  RunPoolCase(allocator_, kNumberTypeFloat32, in_shape, out_shape, pool_case, kFp32ErrBound, 2, &reference);
  EXPECT_EQ(3, CountReferenceValuesAt(reference, kRelu6Clip))
    << "the reference never reached the upper bound, so nothing here tested that it is applied";
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_PartialWindowIsRejected) {
  // Windows of 2 stepping by 2 over an extent of 5 leave a row and a column outside every window, and the
  // DSP would average that last window over fewer samples than Lite counts.
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 5, 5, 2}, 4, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 3, 3, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Ceil);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_ResizeAfterCreationStillHoldsTheContract) {
  // The creator hands back a kernel whose output shape is still unknown and never calls CheckSpecs, and
  // ReSize() only asks the output whether it is settled. Run has to settle the geometry itself.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> out_shape = {1, 2, 2, 2};
  auto *input = MakePoolTensor(kNumberTypeFloat32, in_shape, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output =
    new lite::Tensor(kNumberTypeFloat32, std::vector<int>{-1, -1, -1, -1}, NHWC, lite::Category::CONST_TENSOR);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  const PoolCase pool_case = {2, 2, 2, 2, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  auto *param = MakePoolingParameter(pool_case.window_h, pool_case.window_w, pool_case.stride_h, pool_case.stride_w, 0,
                                     0, 0, 0, pool_case.act_type, pool_case.global, pool_case.round_type);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);

  output->set_shape(out_shape);
  ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  VerifyAgainstReference(input, output, in_shape, out_shape, pool_case, kFp32ErrBound);

  delete kernel;
  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_PadModeSameIsRejected) {
  // Under Pad_same the padding a pool really uses is derived at runtime while these fields can say 0, so
  // the kernel declines the graph and the scheduler keeps the CPU path.
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 2, 2, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  param->pad_mode_ = Pad_same;
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_PaddingIsRejected) {
  // The DSP divides the sum by the samples it actually read; Lite counts the whole window. Any padding
  // would silently change the mean, so a padded pool stays on the CPU.
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 3, 3, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 1, 1, 1, 1, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_OutputShapeNotFollowingFromTheWindowIsRejected) {
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 3, 2, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_WindowLargerThanInputIsRejected) {
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 1, 1, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(5, 5, 1, 1, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_UnknownSpatialOutputIsNotPooled) {
  // The creator skips CheckSpecs while the output still carries a -1, so an uninferred spatial pair reaches the
  // geometry check at Prepare. The tiling identity alone cannot be trusted to catch it: a window two strides
  // wider than the plane makes (output - 1) * stride + window come out exactly the input size for an output of
  // -1, and that would go over to the device as a negative count of windows to loop. The output is never
  // allocated, because a shape that is not settled has no size to allocate.
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output =
    new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, -1, -1, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_NE(output, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(8, 8, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);
  EXPECT_EQ(lite::RET_ERROR, kernel->Prepare());

  delete kernel;
  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_ActivationWithoutClipIsRejected) {
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 2, 2, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  param->act_type_ = static_cast<ActType>(kUnknownActType);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_InputRankWithoutWidthIsRejected) {
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 2, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_OutputDtypeChangeIsRejected) {
  // One dtype goes in and the same dtype comes out, so a mixed pair would be read as garbage.
  InitDSPRuntime();
  auto *input = MakePoolTensor(kNumberTypeFloat32, std::vector<int>{1, 4, 4, 2}, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat16, std::vector<int>{1, 2, 2, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakePoolingParameter(2, 2, 2, 2, 0, 0, 0, 0, ActType_No, false, RoundType_Floor);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_EQ(nullptr, kernel);

  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolFusion, Fp32_ResizeToBrokenGeometryFailsInRun) {
  // A resized graph can skip Prepare, and ReSize only asks whether the output still holds -1, so the
  // broken geometry has to be caught by Run before any pointer goes to the device.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  auto *input = MakePoolTensor(kNumberTypeFloat32, in_shape, 0, allocator_);
  ASSERT_NE(input, nullptr);
  auto *output = new lite::Tensor(kNumberTypeFloat32, std::vector<int>{1, 2, 2, 2}, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  const PoolCase pool_case = {2, 2, 2, 2, ActType_No, -FLT_MAX, FLT_MAX, false, RoundType_Floor};
  auto *param = MakePoolingParameter(pool_case.window_h, pool_case.window_w, pool_case.stride_h, pool_case.stride_w, 0,
                                     0, 0, 0, pool_case.act_type, pool_case.global, pool_case.round_type);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({input}, {output}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());

  output->set_shape(std::vector<int>{1, 3, 3, 2});
  ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  delete input;
  delete output;
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
