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
#include "nnacl_c/fp32_grad/binary_cross_entropy.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kPredictionsIdx = 0;
constexpr size_t kLabelsIdx = 1;
constexpr size_t kWeightIdx = 2;
constexpr size_t kLossIdx = 0;
constexpr int kLength = 256;
constexpr int kHalfLength = kLength / 2;
constexpr int kScalarLength = 1;
// Predictions stay strictly inside (0, 1), which is the only place the two logarithms the loss takes are
// finite, and the walk covers that interval in even steps so both terms of the pair carry weight.
constexpr double kPredictionBase = 0.1;
constexpr double kPredictionWidth = 0.8;
constexpr size_t kPredictionCycle = 97;
// A binary target alternates at a period sharing no divisor with the prediction cycle, so every pairing of the
// two halves of the formula is met somewhere in the buffer.
constexpr size_t kLabelCycle = 3;
// The weight varies rather than sitting at one value: a kernel that treated it as a constant would be caught.
constexpr double kWeightBase = 0.5;
constexpr double kWeightStep = 0.25;
constexpr size_t kWeightCycle = 7;
constexpr double kWeightAbsent = 1.0;
// The epsilon the reference adds inside both logarithms, taken from the CPU implementation of the operator.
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
      ADD_FAILURE() << "binary_cross_entropy test: no value was stored for dtype " << static_cast<int>(t) << ".";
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
      ADD_FAILURE() << "binary_cross_entropy test: left the buffer alone for dtype " << static_cast<int>(t) << ".";
      break;
  }
}

double PredictionValueOf(size_t i) {
  return kPredictionBase +
         kPredictionWidth * (static_cast<double>(i % kPredictionCycle) / static_cast<double>(kPredictionCycle - 1));
}

double LabelValueOf(size_t i) { return (i % kLabelCycle == 0) ? 1.0 : 0.0; }

double WeightValueOf(size_t i) { return kWeightBase + static_cast<double>(i % kWeightCycle) * kWeightStep; }

// One element of the loss: whichever of the two logarithms the label selects, negated and scaled.
double ElementLossOf(double prediction, double label, double weight) {
  return -weight *
         (label * std::log(prediction + kBceEpsilon) + (1.0 - label) * std::log(1.0 - prediction + kBceEpsilon));
}

size_t ElementsOf(const std::vector<int> &shape) {
  return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>()));
}

// What a case asks of the kernel: the widths and layouts of the tensors, whether a weight is there, and how
// the loss is reduced. One description serves the accepted and the rejected paths alike.
struct Layout {
  TypeId dtype;
  TypeId labels_dtype;
  TypeId loss_dtype;
  std::vector<int> shape;
  std::vector<int> labels_shape;
  std::vector<int> weight_shape;
  std::vector<int> loss_shape;
  bool with_weight;
  int reduction;
};

// The description every accepted case starts from: one width everywhere, labels beside predictions, one value
// out for a reduced loss, and a weight to scale each element by.
Layout Accepted(TypeId dtype, int reduction) {
  const std::vector<int> shape = {kLength};
  const std::vector<int> scalar = {kScalarLength};
  const bool unreduced = reduction == Reduction_None;
  return {dtype, dtype, dtype, shape, shape, shape, unreduced ? shape : scalar, true, reduction};
}
}  // namespace

class TestDSP_BinaryCrossEntropy : public DSPCommonTest {
 public:
  // One accepted case: predictions and labels of the given width, reduced the way the layout says.
  void RunBceCase(const Layout &layout) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = BuildGraph(layout, &inputs, &outputs);
    ASSERT_NE(param, nullptr);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, layout.dtype, NHWC,
                                   schema::PrimitiveType_BinaryCrossEntropy};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // The reference runs over the values the device was actually given, not over the doubles the case started
    // from, so a width that cannot hold one of them is met the same way on both sides.
    auto *predictions = inputs[kPredictionsIdx];
    auto *labels = inputs[kLabelsIdx];
    auto *weight = layout.with_weight ? inputs[kWeightIdx] : nullptr;
    auto *loss = outputs[kLossIdx];
    const size_t n = ElementsOf(layout.shape);
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const auto scale = (weight == nullptr) ? kWeightAbsent : LoadAsDouble(weight->MutableData(), i, layout.dtype);
      const auto value = ElementLossOf(LoadAsDouble(predictions->MutableData(), i, layout.dtype),
                                       LoadAsDouble(labels->MutableData(), i, layout.labels_dtype), scale);
      if (layout.reduction == Reduction_None) {
        ExpectClose(LoadAsDouble(loss->MutableData(), i, layout.loss_dtype), value, layout.dtype, i);
      }
      total += value;
    }
    if (layout.reduction != Reduction_None) {
      const auto divisor = (layout.reduction == Reduction_Mean) ? static_cast<double>(n) : 1.0;
      ExpectClose(LoadAsDouble(loss->MutableData(), 0, layout.loss_dtype), total / divisor, layout.dtype, 0);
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
      new lite::Tensor(dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    std::vector<lite::Tensor *> outputs = {
      new lite::Tensor(dtype, {kScalarLength}, mindspore::NHWC, lite::Category::CONST_TENSOR)};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_BinaryCrossEntropy};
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
                                   schema::PrimitiveType_BinaryCrossEntropy};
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
      ADD_FAILURE() << "binary_cross_entropy test: could not back a tensor of " << shape.size() << " ranks.";
      delete tensor;
      return nullptr;
    }
    for (size_t i = 0; i < count; ++i) {
      StoreInput(tensor->MutableData(), i, dtype, valueOf(i));
    }
    return tensor;
  }

  // The graph the layout describes: two or three filled inputs, a cleared loss, and the parameter to go with
  // them. The kernel the creator returns takes ownership of that parameter, so a graph that could not be
  // built hands back nullptr and nothing else: the caller's ASSERT_NE stops the case before any of it is used.
  OpParameter *BuildGraph(const Layout &layout, std::vector<lite::Tensor *> *inputs,
                          std::vector<lite::Tensor *> *outputs) {
    auto *param = static_cast<BinaryCrossEntropyParameter *>(malloc(sizeof(BinaryCrossEntropyParameter)));
    if (param == nullptr) {
      ADD_FAILURE() << "binary_cross_entropy test: no memory for the parameter.";
      return nullptr;
    }
    std::memset(param, 0, sizeof(BinaryCrossEntropyParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_BinaryCrossEntropy;
    param->reduction = layout.reduction;

    auto *predictions = MakeFilled(layout.dtype, layout.shape, ElementsOf(layout.shape), PredictionValueOf);
    auto *labels = MakeFilled(layout.labels_dtype, layout.labels_shape, ElementsOf(layout.labels_shape), LabelValueOf);
    auto *weight = layout.with_weight
                     ? MakeFilled(layout.dtype, layout.weight_shape, ElementsOf(layout.weight_shape), WeightValueOf)
                     : nullptr;
    auto *loss = new lite::Tensor(layout.loss_dtype, layout.loss_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    if (loss->MallocData(allocator_) != lite::RET_OK) {
      ADD_FAILURE() << "binary_cross_entropy test: no memory for the loss.";
      delete loss;
      loss = nullptr;
    } else {
      std::memset(loss->MutableData(), 0, ElementsOf(layout.loss_shape) * lite::DataTypeSize(layout.loss_dtype));
    }
    if (predictions == nullptr || labels == nullptr || (layout.with_weight && weight == nullptr) || loss == nullptr) {
      delete predictions;
      delete labels;
      delete weight;
      delete loss;
      free(param);
      return nullptr;
    }
    inputs->push_back(predictions);
    inputs->push_back(labels);
    if (weight != nullptr) {
      inputs->push_back(weight);
    }
    outputs->push_back(loss);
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
      << "binary_cross_entropy differs at element " << at;
  }
};

TEST_F(TestDSP_BinaryCrossEntropy, Fp32MeanWithWeight) { RunBceCase(Accepted(kNumberTypeFloat32, Reduction_Mean)); }
TEST_F(TestDSP_BinaryCrossEntropy, Fp32SumWithoutWeight) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Sum);
  layout.with_weight = false;
  RunBceCase(layout);
}
// The unreduced form leaves one value per prediction, which is where the extent of the output is decided.
TEST_F(TestDSP_BinaryCrossEntropy, Fp32NoneWithWeight) { RunBceCase(Accepted(kNumberTypeFloat32, Reduction_None)); }
TEST_F(TestDSP_BinaryCrossEntropy, Fp32NoneWithoutWeight) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_None);
  layout.with_weight = false;
  RunBceCase(layout);
}
TEST_F(TestDSP_BinaryCrossEntropy, Fp16MeanWithWeight) { RunBceCase(Accepted(kNumberTypeFloat16, Reduction_Mean)); }
TEST_F(TestDSP_BinaryCrossEntropy, Fp16SumWithoutWeight) {
  auto layout = Accepted(kNumberTypeFloat16, Reduction_Sum);
  layout.with_weight = false;
  RunBceCase(layout);
}

TEST_F(TestDSP_BinaryCrossEntropy, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
TEST_F(TestDSP_BinaryCrossEntropy, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_BinaryCrossEntropy, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
TEST_F(TestDSP_BinaryCrossEntropy, BoolIsRejected) { ExpectNoKernel(kNumberTypeBool); }
TEST_F(TestDSP_BinaryCrossEntropy, Complex64IsRejected) { ExpectNoKernel(kNumberTypeComplex64); }
// The device reads the labels in the width it was handed the predictions in, so a mixed pair is not this
// operator.
TEST_F(TestDSP_BinaryCrossEntropy, LabelsWidthDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.labels_dtype = kNumberTypeInt32;
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropy, LossWidthDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.loss_dtype = kNumberTypeInt32;
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropy, LabelsShapeDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.labels_shape = {kHalfLength};
  ExpectRejected(layout);
}
// A weight of another layout pairs elements the loss never described side by side.
TEST_F(TestDSP_BinaryCrossEntropy, WeightShapeDiffersIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.weight_shape = {kHalfLength};
  ExpectRejected(layout);
}
// A reduced loss is a single value; a buffer the size of the predictions belongs to the unreduced form, and the
// device would write past what the shape promises in the other case.
TEST_F(TestDSP_BinaryCrossEntropy, LossExtentForReductionIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_Mean);
  layout.loss_shape = {kLength};
  ExpectRejected(layout);
}
TEST_F(TestDSP_BinaryCrossEntropy, UnreducedLossExtentIsRejected) {
  auto layout = Accepted(kNumberTypeFloat32, Reduction_None);
  layout.loss_shape = {kScalarLength};
  ExpectRejected(layout);
}
// Nothing outside Sum, Mean and None reduces a loss, and the code travels to the device as it stands.
TEST_F(TestDSP_BinaryCrossEntropy, ReductionIsNotSupported) {
  auto layout = Accepted(kNumberTypeFloat32, kUnsupportedReduction);
  ExpectRejected(layout);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
