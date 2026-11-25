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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/arithmetic_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kDyOperand = 0;
constexpr size_t kX1Operand = 1;
constexpr size_t kX2Operand = 2;
constexpr size_t kAllInputs = 3;
constexpr size_t kFewerInputs = 2;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;
// The operands are filled from cycles of quarter and half steps, so every value is exact in fp16 and no
// divisor reaches zero.
constexpr int kDyCycle = 9;
constexpr int kDyMiddle = 4;
constexpr float kDyStep = 0.25f;
constexpr int kX1Cycle = 7;
constexpr int kX1Middle = 3;
constexpr float kX1Step = 0.5f;
constexpr float kX2Base = 1.0f;
constexpr int kX2Cycle = 5;
constexpr float kX2Step = 0.5f;
// The two graphs: a flat thousand elements, and rows that share one divisor or one dividend.
constexpr int kFlatLength = 1000;
constexpr int kRows = 4;
constexpr int kRowLength = 64;
// A finite non-zero byte pattern, so an output the kernel forgot to clear cannot look like a zero.
constexpr int kStaleFillByte = 0x3c;
// The answer of the element scan when no element disagrees.
constexpr int kNoMismatch = -1;
// The axis width that broadcasts into any other width.
constexpr int kBroadcastUnit = 1;

struct GradCase {
  std::vector<int> dy_shape;
  std::vector<int> x1_shape;
  std::vector<int> x2_shape;
  TypeId dtype;
  float tolerance;
};

// One shape widened to the common rank, with the row-major stride of every axis.
struct AlignedShape {
  std::vector<int> dims;
  std::vector<int> strides;
};

class TestDSP_DivGrad : public DSPCommonTest {};

lite::Tensor *MakeValueTensor(TypeId dtype, const std::vector<int> &shape, size_t operand,
                              const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  const auto count = tensor->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    float value = 0.0f;
    if (operand == kDyOperand) {
      value = static_cast<float>(static_cast<int>(i % kDyCycle) - kDyMiddle) * kDyStep;
    } else if (operand == kX1Operand) {
      value = static_cast<float>(static_cast<int>(i % kX1Cycle) - kX1Middle) * kX1Step;
    } else {
      value = kX2Base + static_cast<float>(i % kX2Cycle) * kX2Step;
    }
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[i] = value;
    } else {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[i] = Fp32ToFp16(value);
    }
  }
  return tensor;
}

void FillWithStaleBytes(lite::Tensor *tensor) {
  std::memset(tensor->MutableData(), kStaleFillByte,
              static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(tensor->data_type()));
}

// LiteKernel::~LiteKernel() releases op_parameter_ with free(), so the parameter has to come from malloc
// rather than new. DivGrad carries no attribute of its own; the CPU gradient kernel reads the broadcast
// shapes of the two operands out of the same arithmetic parameter.
ArithmeticParameter *MakeParameter(const std::vector<int> &x1_shape, const std::vector<int> &x2_shape,
                                   const std::vector<int> &dy_shape) {
  auto *param = static_cast<ArithmeticParameter *>(malloc(sizeof(ArithmeticParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(ArithmeticParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_DivGrad);
  param->ndim_ = std::max({x1_shape.size(), x2_shape.size(), dy_shape.size()});
  return param;
}

std::vector<float> FloatValues(const lite::Tensor *tensor) {
  std::vector<float> values(static_cast<size_t>(tensor->ElementsNum()), 0.0f);
  if (tensor->data_type() == kNumberTypeFloat16) {
    auto *bits = reinterpret_cast<const uint16_t *>(tensor->data());
    std::transform(bits, bits + values.size(), values.begin(), [](uint16_t value) { return Fp16ToFp32(value); });
    return values;
  }
  auto *data = reinterpret_cast<const float *>(tensor->data());
  values.assign(data, data + values.size());
  return values;
}

AlignedShape AlignShape(const std::vector<int> &shape, size_t rank) {
  std::vector<int> dims(rank - shape.size(), kBroadcastUnit);
  dims.insert(dims.end(), shape.begin(), shape.end());
  std::vector<int> strides(rank, kBroadcastUnit);
  for (size_t axis = rank - 1; axis > 0; --axis) {
    strides[axis - 1] = strides[axis] * dims[axis];
  }
  return AlignedShape{dims, strides};
}

// Where one element of the result sits on every axis of the aligned shape.
std::vector<size_t> AxisPositions(const AlignedShape &shape, size_t linear) {
  std::vector<size_t> positions(shape.dims.size());
  std::transform(
    shape.strides.begin(), shape.strides.end(), shape.dims.begin(), positions.begin(),
    [linear](int stride, int dim) { return (linear / static_cast<size_t>(stride)) % static_cast<size_t>(dim); });
  return positions;
}

// The axis positions folded into a linear index of an operand: an axis the operand did not carry, which the
// broadcast widened, always contributes its first element.
size_t OperandIndex(const AlignedShape &operand, const std::vector<size_t> &positions) {
  std::vector<int64_t> steps(operand.dims.size());
  std::transform(positions.begin(), positions.end(), operand.dims.begin(), steps.begin(),
                 [](size_t position, int dim) { return dim == kBroadcastUnit ? 0 : static_cast<int64_t>(position); });
  return static_cast<size_t>(
    std::inner_product(steps.begin(), steps.end(), operand.strides.begin(), static_cast<int64_t>(0)));
}

// One graph of the operator, with the two gradients the forward pass left behind.
class GradTensors {
 public:
  GradTensors(const GradCase &graph, const std::shared_ptr<DSPAllocator> &allocator) : graph_(graph) {
    allocator_ = allocator;
    dy_ = MakeValueTensor(graph.dtype, graph.dy_shape, kDyOperand, allocator);
    x1_ = MakeValueTensor(graph.dtype, graph.x1_shape, kX1Operand, allocator);
    x2_ = MakeValueTensor(graph.dtype, graph.x2_shape, kX2Operand, allocator);
    dx1_ = new lite::Tensor(graph.dtype, graph.x1_shape, NHWC, lite::Category::CONST_TENSOR);
    dx2_ = new lite::Tensor(graph.dtype, graph.x2_shape, NHWC, lite::Category::CONST_TENSOR);
  }

  bool AreUsable() const {
    if (dy_ == nullptr || x1_ == nullptr || x2_ == nullptr) {
      return false;
    }
    return dx1_->MallocData(allocator_) == lite::RET_OK && dx2_->MallocData(allocator_) == lite::RET_OK;
  }

  std::vector<lite::Tensor *> Inputs(size_t count) const {
    std::vector<lite::Tensor *> all = {dy_, x1_, x2_};
    all.resize(count);
    return all;
  }

  std::vector<lite::Tensor *> Outputs() const { return {dx1_, dx2_}; }

  void ClearOutputs() const {
    FillWithStaleBytes(dx1_);
    FillWithStaleBytes(dx2_);
  }

  void Release() const {
    delete dy_;
    delete x1_;
    delete x2_;
    delete dx1_;
    delete dx2_;
  }

  const lite::Tensor *dy() const { return dy_; }
  const lite::Tensor *x1() const { return x1_; }
  const lite::Tensor *x2() const { return x2_; }
  const lite::Tensor *dx1() const { return dx1_; }
  const lite::Tensor *dx2() const { return dx2_; }

 private:
  GradCase graph_;
  std::shared_ptr<DSPAllocator> allocator_{};
  lite::Tensor *dy_{nullptr};
  lite::Tensor *x1_{nullptr};
  lite::Tensor *x2_{nullptr};
  lite::Tensor *dx1_{nullptr};
  lite::Tensor *dx2_{nullptr};
};

// dx1 = dy / x2 and dx2 = -dy * x1 / (x2 * x2), counted once per element of dy and summed over the axes an
// operand left out.
void ReferenceDivGrad(const GradTensors &tensors, const GradCase &graph, std::vector<float> *dx1,
                      std::vector<float> *dx2) {
  const auto dy = FloatValues(tensors.dy());
  const auto x1 = FloatValues(tensors.x1());
  const auto x2 = FloatValues(tensors.x2());
  const size_t rank = std::max({graph.dy_shape.size(), graph.x1_shape.size(), graph.x2_shape.size()});
  const auto aligned_dy = AlignShape(graph.dy_shape, rank);
  const auto aligned_x1 = AlignShape(graph.x1_shape, rank);
  const auto aligned_x2 = AlignShape(graph.x2_shape, rank);
  std::fill(dx1->begin(), dx1->end(), 0.0f);
  std::fill(dx2->begin(), dx2->end(), 0.0f);
  for (size_t i = 0; i < dy.size(); ++i) {
    const auto positions = AxisPositions(aligned_dy, i);
    const auto index_x1 = OperandIndex(aligned_x1, positions);
    const auto index_x2 = OperandIndex(aligned_x2, positions);
    (*dx1)[index_x1] += dy[i] / x2[index_x2];
    (*dx2)[index_x2] += -dy[i] * x1[index_x1] / (x2[index_x2] * x2[index_x2]);
  }
}

// The first element the device disagrees with the reference on, counted from zero, or -1 when every element
// agrees.
int FirstMismatch(const std::vector<float> &got, const std::vector<float> &expected, float tolerance) {
  std::vector<float> error(expected.size());
  std::transform(got.begin(), got.end(), expected.begin(), error.begin(),
                 [](float value, float want) { return std::fabs(value - want); });
  const auto bad = std::find_if(error.begin(), error.end(), [tolerance](float value) { return value > tolerance; });
  return bad == error.end() ? kNoMismatch : static_cast<int>(bad - error.begin());
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 const GradCase &graph, ArithmeticParameter *param, lite::InnerContext *ctx) {
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, graph.dtype, NHWC, schema::PrimitiveType_DivGrad};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    return nullptr;
  }
  return creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
}

void RunDivGradCase(const GradCase &graph, const std::shared_ptr<DSPAllocator> &allocator) {
  GradTensors tensors(graph, allocator);
  ASSERT_TRUE(tensors.AreUsable());
  tensors.ClearOutputs();
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = MakeParameter(graph.x1_shape, graph.x2_shape, graph.dy_shape);
  ASSERT_NE(param, nullptr);
  auto *kernel = CreateKernel(tensors.Inputs(kAllInputs), tensors.Outputs(), graph, param, ctx);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(lite::RET_OK, kernel->Prepare());
  ASSERT_EQ(lite::RET_OK, kernel->Run());

  std::vector<float> expected_dx1(static_cast<size_t>(tensors.dx1()->ElementsNum()), 0.0f);
  std::vector<float> expected_dx2(static_cast<size_t>(tensors.dx2()->ElementsNum()), 0.0f);
  ReferenceDivGrad(tensors, graph, &expected_dx1, &expected_dx2);

  const auto got_dx1 = FloatValues(tensors.dx1());
  const int bad_dx1 = FirstMismatch(got_dx1, expected_dx1, graph.tolerance);
  ASSERT_LT(bad_dx1, 0) << "dx1 element " << bad_dx1 << ": DSP " << got_dx1[bad_dx1] << " against the reference "
                        << expected_dx1[bad_dx1];
  const auto got_dx2 = FloatValues(tensors.dx2());
  const int bad_dx2 = FirstMismatch(got_dx2, expected_dx2, graph.tolerance);
  ASSERT_LT(bad_dx2, 0) << "dx2 element " << bad_dx2 << ": DSP " << got_dx2[bad_dx2] << " against the reference "
                        << expected_dx2[bad_dx2];

  delete kernel;
  delete ctx;
  tensors.Release();
}

// The registry answer for a graph whose input count was trimmed, told as a bool so the caller owns the
// cleanup; ASSERT_* has nothing to return from here.
bool GradKernelIsRejected(const GradCase &graph, size_t input_count, const std::shared_ptr<DSPAllocator> &allocator) {
  GradTensors tensors(graph, allocator);
  if (!tensors.AreUsable()) {
    tensors.Release();
    return false;
  }
  auto *ctx = new lite::InnerContext;
  auto *param = MakeParameter(graph.x1_shape, graph.x2_shape, graph.dy_shape);
  if (ctx->Init() != lite::RET_OK || param == nullptr) {
    delete ctx;
    free(param);
    tensors.Release();
    return false;
  }
  // A creator the registry never handed out comes back as a null kernel as well, which would let this case pass
  // on an operator nobody registered at all. Only a graph the kernel itself turned down counts as a refusal, and
  // the parameter no kernel took ownership of has to go back to the heap.
  const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, graph.dtype, NHWC, schema::PrimitiveType_DivGrad};
  const auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    ADD_FAILURE() << "no DSP creator is registered for dtype " << static_cast<int>(graph.dtype);
    delete ctx;
    free(param);
    tensors.Release();
    return false;
  }
  const auto inputs = tensors.Inputs(input_count);
  const auto outputs = tensors.Outputs();
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
  const bool refused = kernel == nullptr;
  delete kernel;
  delete ctx;
  tensors.Release();
  return refused;
}

GradCase MakeFlatCase(TypeId dtype, float tolerance) {
  return GradCase{{kFlatLength}, {kFlatLength}, {kFlatLength}, dtype, tolerance};
}

GradCase MakeRowCase(TypeId dtype, float tolerance) {
  return GradCase{{kRows, kRowLength}, {kRows, kRowLength}, {kRows, kBroadcastUnit}, dtype, tolerance};
}
}  // namespace

TEST_F(TestDSP_DivGrad, Fp32_EqualShapes) {
  InitDSPRuntime();
  RunDivGradCase(MakeFlatCase(kNumberTypeFloat32, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, Fp16_EqualShapes) {
  InitDSPRuntime();
  RunDivGradCase(MakeFlatCase(kNumberTypeFloat16, kFp16ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, Fp32_BroadcastX2) {
  // One divisor per row: the gradient of x2 collects the rows the forward division spread it over.
  InitDSPRuntime();
  RunDivGradCase(MakeRowCase(kNumberTypeFloat32, kFp32ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, Fp32_BroadcastX1) {
  // One dividend per row: the gradient of x1 collects the rows the forward division spread it over.
  InitDSPRuntime();
  auto graph = MakeRowCase(kNumberTypeFloat32, kFp32ErrBound);
  graph.x1_shape = {kRows, kBroadcastUnit};
  graph.x2_shape = {kRows, kRowLength};
  RunDivGradCase(graph, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, Fp16_BroadcastX2) {
  // The reduction that folds a broadcast operand back has to run on halves too, where the sums the fp32 case
  // only glances at are carried in ten bits of mantissa.
  InitDSPRuntime();
  RunDivGradCase(MakeRowCase(kNumberTypeFloat16, kFp16ErrBound), allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, Fp16_BroadcastX1) {
  InitDSPRuntime();
  auto graph = MakeRowCase(kNumberTypeFloat16, kFp16ErrBound);
  graph.x1_shape = {kRows, kBroadcastUnit};
  graph.x2_shape = {kRows, kRowLength};
  RunDivGradCase(graph, allocator_);
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, RejectsMissingOperand) {
  // DivGrad reads dy, x1 and x2; with one of them gone the node has to be refused at creation.
  InitDSPRuntime();
  ASSERT_TRUE(GradKernelIsRejected(MakeFlatCase(kNumberTypeFloat32, kFp32ErrBound), kFewerInputs, allocator_));
  UninitDSPRuntime();
}

TEST_F(TestDSP_DivGrad, RejectsIncompatibleBroadcast) {
  // An operand axis that is neither the result axis nor the broadcast unit cannot be reduced back to.
  InitDSPRuntime();
  auto graph = MakeRowCase(kNumberTypeFloat32, kFp32ErrBound);
  graph.x2_shape = {kRows, kBroadcastUnit + 1};
  ASSERT_TRUE(GradKernelIsRejected(graph, kAllInputs, allocator_));
  UninitDSPRuntime();
}
}  // namespace mindspore::lite::dsp::test

#endif
