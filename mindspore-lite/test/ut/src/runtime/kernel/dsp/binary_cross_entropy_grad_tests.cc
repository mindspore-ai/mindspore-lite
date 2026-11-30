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
#include <functional>
#include <numeric>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "nnacl_c/fp32_grad/binary_cross_entropy_grad.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kPredictionsIdx = 0;
constexpr size_t kLabelsIdx = 1;
constexpr size_t kDlossIdx = 2;
constexpr size_t kWeightIdx = 3;
constexpr size_t kDxIdx = 0;
constexpr int kLength = 256;
constexpr int kHalfLength = kLength / 2;
constexpr int kScalarLength = 1;
// The predictions are a probability, so the denominator the gradient divides by stays away from both ends of
// the interval it lives on.
constexpr double kPredictionBase = 0.1;
constexpr double kPredictionWidth = 0.8;
constexpr size_t kPredictionCycle = 97;
// A binary target at a period sharing no divisor with the prediction cycle, so both labels meet both sides of
// the difference the gradient is built from.
constexpr size_t kLabelCycle = 3;
constexpr double kWeightBase = 0.5;
constexpr double kWeightStep = 0.25;
constexpr size_t kWeightCycle = 7;
constexpr double kWeightAbsent = 1.0;
// The gradient of the loss arrives either once for the whole buffer or once per element, depending on the
// reduction; it walks a small range so neither reading of it can pass for the other.
constexpr double kDlossBase = 0.25;
constexpr double kDlossStep = 0.05;
constexpr size_t kDlossCycle = 5;
// The epsilon the gradient clamps its denominator with, taken from the CPU implementation of the operator.
constexpr double kBceEpsilon = 1e-12;
// A code past the three the schema's ReductionType holds, which the kernel passes on to the device as it stands.
constexpr int kUnsupportedReduction = Reduction_None + 1;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;

double LoadAsDouble(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    case kNumberTypeInt32:
      // A width the operator does not take: the rejection cases fill a tensor with it to put one operand out
      // of step with the rest, and never compare what comes back.
      return static_cast<double>(reinterpret_cast<const int32_t *>(buf)[i]);
    default:
      ADD_FAILURE() << "binary_cross_entropy_grad test: no value was stored for dtype " << static_cast<int>(t) << ".";
      return 0.0;
  }
}

void StoreInput(void *buf, size_t i, TypeId t, double v) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(v);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[i] = static_cast<int32_t>(v);
      break;
    default:
      ADD_FAILURE() << "binary_cross_entropy_grad test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

double PredictionValueOf(size_t i) {
  return kPredictionBase +
         kPredictionWidth * (static_cast<double>(i % kPredictionCycle) / static_cast<double>(kPredictionCycle - 1));
}

double LabelValueOf(size_t i) { return (i % kLabelCycle == 0) ? 1.0 : 0.0; }

double WeightValueOf(size_t i) { return kWeightBase + static_cast<double>(i % kWeightCycle) * kWeightStep; }

double DlossValueOf(size_t i) { return kDlossBase + static_cast<double>(i % kDlossCycle) * kDlossStep; }

// One element of the gradient: the difference between prediction and target over how far the prediction sits
// from either end, scaled by the weight and by the gradient of the loss it was computed against.
double ElementGradientOf(double prediction, double label, double weight, double dloss) {
  const auto denominator = std::max(prediction * (1.0 - prediction), kBceEpsilon);
  return weight * (prediction - label) / denominator * dloss;
}

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}

// What a case asks of the kernel: the widths and layouts of the four tensors, whether a weight is there, and
// how the loss behind the incoming gradient was reduced.
struct Layout {
  TypeId dtype;
  TypeId labels_dtype;
  TypeId dloss_dtype;
  TypeId dx_dtype;
  TypeId weight_dtype;
  std::vector<int> shape;
  std::vector<int> labels_shape;
  std::vector<int> dloss_shape;
  std::vector<int> weight_shape;
  std::vector<int> dx_shape;
  bool with_weight;
  int reduction;
};

// The description every accepted case starts from: one width everywhere, the gradient of a reduced loss held
// once, labels beside predictions, and a weight to scale each element by.
Layout Accepted(TypeId dtype, int reduction) {
  const std::vector<int> shape = {kLength};
  const std::vector<int> scalar = {kScalarLength};
  const bool unreduced = reduction == Reduction_None;
  return {dtype, dtype, dtype, dtype, dtype, shape, shape, unreduced ? shape : scalar, shape, shape, true, reduction};
}
}  // namespace

class TestDSP_BinaryCrossEntropyGrad : public DSPCommonTest {
 public:
  // One accepted case: the gradient of the loss met by the predictions and labels it was computed with.
  void RunBceGradCase(const Layout &layout) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = BuildGraph(layout, &inputs, &outputs);
    ASSERT_NE(param, nullptr);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, layout.dtype, NHWC,
                                   schema::PrimitiveType_BinaryCrossEntropyGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // The reference runs over the values the device was given. A reduced loss carries its gradient once, and
    // the mean shares it over the elements; anything past that first value is beside the point.
    auto *predictions = inputs[kPredictionsIdx];
    auto *labels = inputs[kLabelsIdx];
    auto *dloss = inputs[kDlossIdx];
    auto *weight = layout.with_weight ? inputs[kWeightIdx] : nullptr;
    auto *dx = outputs[kDxIdx];
    const size_t n = ElementsOf(layout.shape);
    const auto leading = LoadAsDouble(dloss->MutableData(), 0, layout.dloss_dtype);
    for (size_t i = 0; i < n; ++i) {
      const auto scale = (weight == nullptr) ? kWeightAbsent : LoadAsDouble(weight->MutableData(), i, layout.dtype);
      const auto carried = layout.reduction == Reduction_None
                             ? LoadAsDouble(dloss->MutableData(), i, layout.dloss_dtype)
                             : (layout.reduction == Reduction_Mean ? leading / static_cast<double>(n) : leading);
      const auto expected =
        ElementGradientOf(LoadAsDouble(predictions->MutableData(), i, layout.dtype),
                          LoadAsDouble(labels->MutableData(), i, layout.labels_dtype), scale, carried);
      ExpectClose(LoadAsDouble(dx->MutableData(), i, layout.dx_dtype), expected, layout.dtype, i);
    }

    delete kernel;
    ReleaseGraph(inputs, outputs, ctx);
  }

  // A key the registry holds nothing for: the operator is left to the CPU rather than run wrong on the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    const std::vector<int> shape = {kLength};
    std::vector<lite::Tensor *> inputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR),
      new lite::Tensor(dtype, {kScalarLength}, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC,
                                   schema::PrimitiveType_BinaryCrossEntropyGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);

    ReleaseGraph(inputs, outputs, ctx);
  }

  // A key the registry does hold, met by a description the kernel itself turns down.
  void ExpectRejected(const Layout &layout) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = BuildGraph(layout, &inputs, &outputs);
    ASSERT_NE(param, nullptr);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, layout.dtype, NHWC,
                                   schema::PrimitiveType_BinaryCrossEntropyGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    // The creator owns the parameter from the call onwards, whether or not it went on to build a kernel.
    delete kernel;
    ReleaseGraph(inputs, outputs, ctx);
  }

 private:
  // A tensor of the case, backed and filled with the values that describe it. A tensor the allocator cannot
  // back is handed back as nullptr: ADD_FAILURE does not stop the case, and the reference below would read
  // through a null buffer rather than report the allocation that failed.
  // The allocator the fixture holds is the one the DSP runtime handed out, so filling a tensor of the case
  // needs nothing beside the values that describe it.
  lite::Tensor *MakeFilled(TypeId dtype, const std::vector<int> &shape, size_t count, double (*valueOf)(size_t)) {
    auto *tensor = new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      ADD_FAILURE() << "binary_cross_entropy_grad test: could not back a tensor of " << shape.size() << " ranks.";
      delete tensor;
      return nullptr;
    }
    for (size_t i = 0; i < count; ++i) {
      StoreInput(tensor->MutableData(), i, dtype, valueOf(i));
    }
    return tensor;
  }

  // The graph the layout describes: three or four filled inputs, a cleared gradient and the parameter to go
  // with them. The kernel the creator returns takes ownership of that parameter.
  OpParameter *BuildGraph(const Layout &layout, std::vector<lite::Tensor *> *inputs,
                          std::vector<lite::Tensor *> *outputs) {
    auto *param = static_cast<BinaryCrossEntropyGradParameter *>(malloc(sizeof(BinaryCrossEntropyGradParameter)));
    if (param == nullptr) {
      ADD_FAILURE() << "binary_cross_entropy_grad test: no memory for the parameter.";
      return nullptr;
    }
    std::memset(param, 0, sizeof(BinaryCrossEntropyGradParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_BinaryCrossEntropyGrad;
    param->reduction = layout.reduction;

    auto *predictions = MakeFilled(layout.dtype, layout.shape, ElementsOf(layout.shape), PredictionValueOf);
    auto *labels = MakeFilled(layout.labels_dtype, layout.labels_shape, ElementsOf(layout.labels_shape), LabelValueOf);
    auto *dloss = MakeFilled(layout.dloss_dtype, layout.dloss_shape, ElementsOf(layout.dloss_shape), DlossValueOf);
    auto *weight = layout.with_weight ? MakeFilled(layout.weight_dtype, layout.weight_shape,
                                                   ElementsOf(layout.weight_shape), WeightValueOf)
                                      : nullptr;
    auto *dx = new lite::Tensor(layout.dx_dtype, layout.dx_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    if (dx->MallocData(allocator_) != lite::RET_OK) {
      ADD_FAILURE() << "binary_cross_entropy_grad test: no memory for the gradient.";
      delete dx;
      dx = nullptr;
    } else {
      std::memset(dx->MutableData(), 0, ElementsOf(layout.dx_shape) * lite::DataTypeSize(layout.dx_dtype));
    }
    if (predictions == nullptr || labels == nullptr || dloss == nullptr || (layout.with_weight && weight == nullptr) ||
        dx == nullptr) {
      delete predictions;
      delete labels;
      delete dloss;
      delete weight;
      delete dx;
      free(param);
      return nullptr;
    }
    inputs->push_back(predictions);
    inputs->push_back(labels);
    inputs->push_back(dloss);
    if (weight != nullptr) {
      inputs->push_back(weight);
    }
    outputs->push_back(dx);
    return reinterpret_cast<OpParameter *>(param);
  }

  // The order the runtime expects: everything the case built, then the DSP runtime last of all.
  void ReleaseGraph(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                    lite::InnerContext *ctx) {
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

  void ExpectClose(double actual, double expected, TypeId dtype, size_t at) {
    const float abs_tol = (dtype == kNumberTypeFloat16) ? kFp16ErrBound : kFp32ErrBound;
    ASSERT_LE(std::fabs(actual - expected), static_cast<double>(abs_tol) * std::max(1.0, std::fabs(expected)))
      << "binary_cross_entropy_grad differs at element " << at;
  }
};

TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp32MeanWithWeight) {
  RunBceGradCase(Accepted(kNumberTypeFloat32, Reduction_Mean));
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp32SumWithoutWeight) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Sum);
  layout.with_weight = false;
  RunBceGradCase(layout);
}
// The unreduced form carries one gradient per element, which is where the extent of dloss is decided.
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp32NoneWithWeight) {
  RunBceGradCase(Accepted(kNumberTypeFloat32, Reduction_None));
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp32NoneWithoutWeight) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_None);
  layout.with_weight = false;
  RunBceGradCase(layout);
}
// A reduced loss reads the one value it was given and looks no further, so a longer buffer beside it is not a
// different function and has no reason to be turned away.
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp32SumWithLongerGradient) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Sum);
  layout.dloss_shape = {kLength};
  RunBceGradCase(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp16MeanWithWeight) {
  RunBceGradCase(Accepted(kNumberTypeFloat16, Reduction_Mean));
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp16SumWithoutWeight) {
  auto layout = Accepted(kNumberTypeFloat16, Reduction_Sum);
  layout.with_weight = false;
  RunBceGradCase(layout);
}

TEST_F(TestDSP_BinaryCrossEntropyGrad, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
TEST_F(TestDSP_BinaryCrossEntropyGrad, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_BinaryCrossEntropyGrad, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_BinaryCrossEntropyGrad, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
TEST_F(TestDSP_BinaryCrossEntropyGrad, Complex64IsRejected) { ExpectNoKernel(kNumberTypeComplex64); }
// The device reads every operand in the width it was handed the predictions in, so one out of step is not this
// operator.
TEST_F(TestDSP_BinaryCrossEntropyGrad, LabelsWidthDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.labels_dtype = kNumberTypeInt32;
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, DlossWidthDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.dloss_dtype = kNumberTypeInt32;
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, DxWidthDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.dx_dtype = kNumberTypeInt32;
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, WeightWidthDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.weight_dtype = kNumberTypeInt32;
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, LabelsShapeDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.labels_shape = {kHalfLength};
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, DxShapeDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.dx_shape = {kHalfLength};
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropyGrad, WeightShapeDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.weight_shape = {kHalfLength};
  ExpectRejected(layout);
}
// An unreduced loss leaves one gradient per element; a shorter buffer would be read past its end.
TEST_F(TestDSP_BinaryCrossEntropyGrad, DlossExtentForReductionIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_None);
  layout.dloss_shape = {kHalfLength};
  ExpectRejected(layout);
}
// Nothing outside Sum, Mean and None reduces a loss, and the code travels to the device as it stands.
TEST_F(TestDSP_BinaryCrossEntropyGrad, ReductionIsNotSupported) {
  auto layout = Accepted(kNumberTypeFloat32, kUnsupportedReduction);
  ExpectRejected(layout);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
