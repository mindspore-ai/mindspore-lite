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
// NHWC for the forward input, the forward output, the gradient and the input gradient.
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
constexpr float kValueStep = 0.5f;
constexpr int kValueCycle = 5;
constexpr int kValueMiddle = 2;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 2e-2f;
// A finite non-zero byte pattern, so an output the kernel forgot to clear cannot look like a zero.
constexpr int kStaleFillByte = 0x3c;
}  // namespace

// One average pool, given once to the parameter and once to the reference, so a value cannot drift
// between the two.
struct GradCase {
  int window_h;
  int window_w;
  int stride_h;
  int stride_w;
  int pad_u;
  int pad_l;
  bool global;
};

// The three tensors the operator is wired to read, in the order it reads them. A refusal that is about a
// missing tensor says which one went missing rather than how many the graph happened to carry.
enum GradInputSlot { kForwardInput, kForwardOutput, kGradient };

// The graph a refusal case dresses the operator in. An empty forward_output_shape stands for the forward
// output carrying the gradient shape, which is what a pooling graph has whenever the windows sat where the
// gradient says they sat; an empty out_shape stands for the input's own shape.
struct RejectCase {
  TypeId dtype = kNumberTypeFloat32;
  std::vector<int> in_shape;
  std::vector<int> grad_shape;
  std::vector<int> forward_output_shape;
  std::vector<int> out_shape;
  TypeId out_dtype = kNumberTypeFloat32;
  GradCase pool;
  bool pad_mode_same = false;
  // The bottom and the right differ from the top and the left, which is the one padding the device has no
  // slot to hear about.
  bool pad_asymmetric = false;
  std::vector<GradInputSlot> inputs = {kForwardInput, kForwardOutput, kGradient};
};

class TestDSP_AvgPoolGrad : public DSPCommonTest {};

namespace {
lite::Tensor *MakeGradTensor(TypeId dtype, const std::vector<int> &shape, int seed,
                             const std::shared_ptr<DSPAllocator> &allocator) {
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
        static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) * kValueStep;
    }
  } else {
    auto *half_data = reinterpret_cast<uint16_t *>(tensor->MutableData());
    for (int64_t i = 0; i < count; ++i) {
      const auto value =
        static_cast<float>(static_cast<int>(i + seed * kValueMiddle) % kValueCycle - kValueMiddle) * kValueStep;
      half_data[i] = Fp32ToFp16(value);
    }
  }
  return tensor;
}

// Fill an output with a finite non-zero pattern to stand in for whatever the buffer held before.
void FillWithStaleBytes(lite::Tensor *tensor) {
  std::memset(tensor->MutableData(), kStaleFillByte,
              static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(tensor->data_type()));
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc
// rather than new. The pool carries one pad per direction while the device is handed the top and the left
// only, so the bottom repeats the top and the right repeats the left -- the one way a case can describe a
// padding the parameter and the reference will both understand.
PoolingParameter *MakePoolingGradParameter(const GradCase &pool_case) {
  auto *param = static_cast<PoolingParameter *>(malloc(sizeof(PoolingParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(PoolingParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_AvgPoolGrad);
  param->pool_mode_ = PoolMode_AvgPool;
  param->round_type_ = RoundType_No;
  param->pad_mode_ = Pad_pad;
  param->act_type_ = ActType_No;
  param->global_ = pool_case.global;
  param->window_h_ = pool_case.window_h;
  param->window_w_ = pool_case.window_w;
  param->stride_h_ = pool_case.stride_h;
  param->stride_w_ = pool_case.stride_w;
  param->pad_u_ = pool_case.pad_u;
  param->pad_d_ = pool_case.pad_u;
  param->pad_l_ = pool_case.pad_l;
  param->pad_r_ = pool_case.pad_l;
  return param;
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype, PoolingParameter *param, lite::InnerContext *ctx) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_AvgPoolGrad};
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

// Every input cell collects dy[oh, ow, c] / (window_h * window_w) from each window it took part in. The
// window stops at the edge of the input but the divisor stays the whole window, which is how Lite's CPU
// average gradient spreads the same value.
void ReferenceAvgPoolGrad(const std::vector<float> &grad_values, std::vector<float> *input_grad,
                          const std::vector<int> &in_shape, const std::vector<int> &grad_shape, int window_h,
                          int window_w, int stride_h, int stride_w, int pad_u, int pad_l) {
  const int batch = in_shape[kBatchDim];
  const int in_h = in_shape[kHeightDim];
  const int in_w = in_shape[kWidthDim];
  const int channel = in_shape[kChannelDim];
  const int out_h = grad_shape[kHeightDim];
  const int out_w = grad_shape[kWidthDim];
  const auto share = 1.0f / static_cast<float>(window_h * window_w);
  for (auto &value : *input_grad) {
    value = 0.0f;
  }
  for (int n = 0; n < batch; ++n) {
    for (int oh = 0; oh < out_h; ++oh) {
      const int over_h = pad_u - oh * stride_h;
      const int first_kh = std::max(0, over_h);
      const int last_kh = std::min(window_h, in_h + over_h);
      for (int ow = 0; ow < out_w; ++ow) {
        const int over_w = pad_l - ow * stride_w;
        const int first_kw = std::max(0, over_w);
        const int last_kw = std::min(window_w, in_w + over_w);
        for (int c = 0; c < channel; ++c) {
          const size_t grad_index = ((static_cast<size_t>(n) * out_h + oh) * out_w + ow) * channel + c;
          const float delta = grad_values[grad_index] * share;
          for (int kh = first_kh; kh < last_kh; ++kh) {
            const int ih = oh * stride_h + kh - pad_u;
            for (int kw = first_kw; kw < last_kw; ++kw) {
              const int iw = ow * stride_w + kw - pad_l;
              const size_t cell_index = ((static_cast<size_t>(n) * in_h + ih) * in_w + iw) * channel + c;
              (*input_grad)[cell_index] += delta;
            }
          }
        }
      }
    }
  }
}

bool MatchesGrad(const lite::Tensor *output, const std::vector<float> &expected, float tolerance, int *bad_index,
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

void RunGradCase(const std::shared_ptr<DSPAllocator> &allocator, TypeId dtype, const std::vector<int> &in_shape,
                 const std::vector<int> &grad_shape, const GradCase &pool_case, float tolerance) {
  auto *forward_input = MakeGradTensor(dtype, in_shape, 3, allocator);
  ASSERT_NE(forward_input, nullptr);
  auto *forward_output = MakeGradTensor(dtype, grad_shape, 1, allocator);
  ASSERT_NE(forward_output, nullptr);
  auto *gradient = MakeGradTensor(dtype, grad_shape, 0, allocator);
  ASSERT_NE(gradient, nullptr);
  auto *input_grad = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(input_grad->MallocData(allocator), lite::RET_OK);
  FillWithStaleBytes(input_grad);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());

  const int window_h = pool_case.global ? in_shape[kHeightDim] : pool_case.window_h;
  const int window_w = pool_case.global ? in_shape[kWidthDim] : pool_case.window_w;
  auto *param = MakePoolingGradParameter(pool_case);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({forward_input, forward_output, gradient}, {input_grad}, dtype, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected(static_cast<size_t>(input_grad->ElementsNum()), 0.0f);
  ReferenceAvgPoolGrad(FloatValues(gradient), &expected, in_shape, grad_shape, window_h, window_w, pool_case.stride_h,
                       pool_case.stride_w, pool_case.pad_u, pool_case.pad_l);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesGrad(input_grad, expected, tolerance, &bad_index, &got_value, &wanted_value))
    << "input gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  delete forward_input;
  delete forward_output;
  delete gradient;
  delete input_grad;
}

// Builds the tensors a graph would hand the operator, asks the registry for a DSP kernel, and reports
// whether it was refused. The tensors only exist to be refused, so they go back the same way. The slots say
// which of the three tensors the graph wired up, so a case about a missing one is missing that one.
bool KernelIsRejected(const std::shared_ptr<DSPAllocator> &allocator, const RejectCase &reject_case) {
  const std::vector<int> &forward_output_shape =
    reject_case.forward_output_shape.empty() ? reject_case.grad_shape : reject_case.forward_output_shape;
  const std::vector<int> &out_shape = reject_case.out_shape.empty() ? reject_case.in_shape : reject_case.out_shape;
  std::vector<lite::Tensor *> built = {nullptr, nullptr, nullptr};
  built[kForwardInput] = MakeGradTensor(reject_case.dtype, reject_case.in_shape, 3, allocator);
  built[kForwardOutput] = MakeGradTensor(reject_case.dtype, forward_output_shape, 1, allocator);
  built[kGradient] = MakeGradTensor(reject_case.dtype, reject_case.grad_shape, 0, allocator);
  auto *input_grad = new lite::Tensor(reject_case.out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
  auto release = [&built, &input_grad]() {
    for (auto *tensor : built) {
      delete tensor;
    }
    delete input_grad;
  };
  if (built[kForwardInput] == nullptr || built[kForwardOutput] == nullptr || built[kGradient] == nullptr) {
    release();
    return false;
  }
  if (input_grad->MallocData(allocator) != lite::RET_OK) {
    release();
    return false;
  }
  auto *ctx = new lite::InnerContext;
  if (ctx->Init() != lite::RET_OK) {
    delete ctx;
    release();
    return false;
  }
  auto *param = MakePoolingGradParameter(reject_case.pool);
  if (param == nullptr) {
    delete ctx;
    release();
    return false;
  }
  if (reject_case.pad_mode_same) {
    param->pad_mode_ = Pad_same;
  }
  if (reject_case.pad_asymmetric) {
    // One cell more at the bottom and at the right than at the top and the left.
    param->pad_d_ = param->pad_u_ + 1;
    param->pad_r_ = param->pad_l_ + 1;
  }
  std::vector<lite::Tensor *> inputs;
  for (const auto slot : reject_case.inputs) {
    inputs.push_back(built[slot]);
  }
  auto *kernel = CreateKernel(inputs, {input_grad}, reject_case.dtype, param, ctx);
  const bool refused = kernel == nullptr;
  delete kernel;
  delete ctx;
  release();
  return refused;
}

// The graph every refusal case starts from: a legal pool over a 4x4 plane of two channels. Each case then
// breaks one thing about it and says which, so the line that differs between two cases is the one at issue.
RejectCase OrdinaryRejectCase() {
  RejectCase reject_case;
  reject_case.in_shape = {1, 4, 4, 2};
  reject_case.grad_shape = {1, 2, 2, 2};
  reject_case.pool = {2, 2, 2, 2, 0, 0, false};
  return reject_case;
}

}  // namespace

TEST_F(TestDSP_AvgPoolGrad, Fp32_Window2x2Stride2) {
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> grad_shape = {1, 2, 2, 2};
  const GradCase pool_case = {2, 2, 2, 2, 0, 0, false};
  RunGradCase(allocator_, kNumberTypeFloat32, in_shape, grad_shape, pool_case, kFp32ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp16_Window2x2Stride2) {
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> grad_shape = {1, 2, 2, 2};
  const GradCase pool_case = {2, 2, 2, 2, 0, 0, false};
  RunGradCase(allocator_, kNumberTypeFloat16, in_shape, grad_shape, pool_case, kFp16ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_OverlappingWindow) {
  // A 4x4 window stepping by 2 hands every interior cell the share of four windows.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 6, 6, 2};
  const std::vector<int> grad_shape = {1, 2, 2, 2};
  const GradCase pool_case = {4, 4, 2, 2, 0, 0, false};
  RunGradCase(allocator_, kNumberTypeFloat32, in_shape, grad_shape, pool_case, kFp32ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_OverhangingWindow) {
  // The last window reaches past the input. The gradient stops at the edge but still divides by the
  // whole window, which is what Lite's CPU average gradient does, so the edge cells collect less.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 5, 5, 2};
  const std::vector<int> grad_shape = {1, 3, 3, 2};
  const GradCase pool_case = {2, 2, 2, 2, 0, 0, false};
  RunGradCase(allocator_, kNumberTypeFloat32, in_shape, grad_shape, pool_case, kFp32ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_BatchAndThreeChannels) {
  InitDSPRuntime();
  const std::vector<int> in_shape = {2, 4, 4, 3};
  const std::vector<int> grad_shape = {2, 2, 2, 3};
  const GradCase pool_case = {2, 2, 2, 2, 0, 0, false};
  RunGradCase(allocator_, kNumberTypeFloat32, in_shape, grad_shape, pool_case, kFp32ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_Global) {
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> grad_shape = {1, 1, 1, 2};
  const GradCase pool_case = {1, 1, 1, 1, 0, 0, true};
  RunGradCase(allocator_, kNumberTypeFloat32, in_shape, grad_shape, pool_case, kFp32ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_RectangularPlaneWithAsymmetricSettings) {
  // This device interface runs one way for height and another for width -- the output pair height first, the
  // input, stride, pad and window pairs width first -- so a plane where height and width differ everywhere is
  // the only shape that says which slot each value landed in. Six by four input, a window of three by two, a
  // stride of one by two, padding along the top edge only, and an output of five by two: swap any one of those
  // pairs and the gradient lands in different cells.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 6, 4, 3};
  const std::vector<int> grad_shape = {1, 5, 2, 3};
  const GradCase pool_case = {3, 2, 1, 2, 1, 0, false};
  RunGradCase(allocator_, kNumberTypeFloat32, in_shape, grad_shape, pool_case, kFp32ErrBound);
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_ResizeAfterCreationStillHoldsTheContract) {
  // The creator hands back a kernel whose output shape is still unknown and never calls CheckSpecs, and
  // ReSize() only asks the output whether it is settled. Run has to settle the geometry itself.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> grad_shape = {1, 2, 2, 2};
  auto *forward_input = MakeGradTensor(kNumberTypeFloat32, in_shape, 3, allocator_);
  ASSERT_NE(forward_input, nullptr);
  auto *forward_output = MakeGradTensor(kNumberTypeFloat32, grad_shape, 1, allocator_);
  ASSERT_NE(forward_output, nullptr);
  auto *gradient = MakeGradTensor(kNumberTypeFloat32, grad_shape, 0, allocator_);
  ASSERT_NE(gradient, nullptr);
  auto *input_grad =
    new lite::Tensor(kNumberTypeFloat32, std::vector<int>{-1, -1, -1, -1}, NHWC, lite::Category::CONST_TENSOR);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  const GradCase pool_case = {2, 2, 2, 2, 0, 0, false};
  auto *param = MakePoolingGradParameter(pool_case);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({forward_input, forward_output, gradient}, {input_grad}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);
  // Preparing a kernel whose output has not been worked out yet has to be survivable: a graph builds its
  // kernels before it finishes inferring shapes, and a dimension that has not arrived is not a broken one. The
  // geometry is checked again when Run finds the shapes settled.
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());

  input_grad->set_shape(in_shape);
  ASSERT_EQ(lite::RET_OK, input_grad->MallocData(allocator_));
  FillWithStaleBytes(input_grad);
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected(static_cast<size_t>(input_grad->ElementsNum()), 0.0f);
  ReferenceAvgPoolGrad(FloatValues(gradient), &expected, in_shape, grad_shape, pool_case.window_h, pool_case.window_w,
                       pool_case.stride_h, pool_case.stride_w, pool_case.pad_u, pool_case.pad_l);
  int bad_index = -1;
  float got_value = 0.0f;
  float wanted_value = 0.0f;
  ASSERT_TRUE(MatchesGrad(input_grad, expected, kFp32ErrBound, &bad_index, &got_value, &wanted_value))
    << "input gradient element " << bad_index << ": DSP " << got_value << " against the reference " << wanted_value;

  delete kernel;
  delete ctx;
  delete forward_input;
  delete forward_output;
  delete gradient;
  delete input_grad;
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_PadModeSameIsRejected) {
  // Pad_same padding is worked out from the window and the stride, so the fields the device is handed
  // may still say 0 and the shift the forward pass really applied would be lost on the way back.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.pad_mode_same = true;
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_NegativePadIsRejected) {
  // A negative pad would make both the device and Lite's CPU walk off the start of the plane.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.pool = {2, 2, 2, 2, -1, -1, false};
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_AsymmetricPadIsRejected) {
  // Padding that differs between the top and the bottom, or the left and the right, has nowhere to go on the
  // way to the device: only the top and the left are packed. Saying no is the honest answer; pooling one way
  // and spreading the gradient back another is what Lite's CPU would never agree to.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.pad_asymmetric = true;
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_ZeroStrideIsRejected) {
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.pool.stride_h = 0;
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_GradientChannelMismatchIsRejected) {
  // The gradient has to sit on the channels the forward input had.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.grad_shape = {1, 2, 2, 3};
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_OutputShapeDiffersFromForwardInputIsRejected) {
  // The gradient lands where the forward input was, so another shape has nowhere to go.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.out_shape = {1, 3, 2, 2};
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_OnlyGradientAndInputIsRejected) {
  // Two of the three tensors is not a graph this operator can read: the plane, the places the windows sat and
  // the gradient are three different things. The forward output is the one left out here, which is what the
  // name says the graph was missing rather than what a count of inputs happens to catch.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.inputs = {kForwardInput, kGradient};
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_OutputDtypeChangeIsRejected) {
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.out_dtype = kNumberTypeFloat16;
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_ForwardOutputRankIsRejected) {
  // The forward output only says where the windows sat, so a tensor that lost a dimension cannot say that.
  // The comparison against the gradient has to be able to notice such a graph at all, rather than shrug at two
  // shapes of different rank and let the graph through to the device.
  InitDSPRuntime();
  auto reject_case = OrdinaryRejectCase();
  reject_case.forward_output_shape = {1, 2, 2};
  ASSERT_TRUE(KernelIsRejected(allocator_, reject_case));
  UninitDSPRuntime();
}

TEST_F(TestDSP_AvgPoolGrad, Fp32_ResizeToBrokenGeometryFailsInRun) {
  // A resized graph can skip Prepare, and ReSize only asks whether the output still holds -1, so the
  // broken geometry has to be caught by Run before any pointer goes to the device.
  InitDSPRuntime();
  const std::vector<int> in_shape = {1, 4, 4, 2};
  const std::vector<int> grad_shape = {1, 2, 2, 2};
  auto *forward_input = MakeGradTensor(kNumberTypeFloat32, in_shape, 3, allocator_);
  ASSERT_NE(forward_input, nullptr);
  auto *forward_output = MakeGradTensor(kNumberTypeFloat32, grad_shape, 1, allocator_);
  ASSERT_NE(forward_output, nullptr);
  auto *gradient = MakeGradTensor(kNumberTypeFloat32, grad_shape, 0, allocator_);
  ASSERT_NE(gradient, nullptr);
  auto *input_grad = new lite::Tensor(kNumberTypeFloat32, in_shape, NHWC, lite::Category::CONST_TENSOR);
  ASSERT_EQ(input_grad->MallocData(allocator_), lite::RET_OK);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  const GradCase pool_case = {2, 2, 2, 2, 0, 0, false};
  auto *param = MakePoolingGradParameter(pool_case);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel({forward_input, forward_output, gradient}, {input_grad}, kNumberTypeFloat32, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());

  // The window settings stay legal; it is the plane the gradient lands on that stops matching the input.
  gradient->set_shape(std::vector<int>{1, 3, 3, 2});
  ASSERT_EQ(lite::RET_OK, gradient->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, kernel->ReSize());
  ASSERT_EQ(lite::RET_ERROR, kernel->Run());

  delete kernel;
  delete ctx;
  delete forward_input;
  delete forward_output;
  delete gradient;
  delete input_grad;
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
