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

#include "src/litert/kernel/dsp/kernel/greater_equal.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_GreaterEqual;

namespace mindspore::kernel {
namespace {
constexpr size_t kInput0Idx = 0;
constexpr size_t kInput1Idx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// armc greater_equal_func lays the three shapes out in a parameter block that holds this many axes for each
// of them, pads the shorter operands up to the tallest with ones, and copies a shape in without asking how
// tall it is. A rank past the block would write over the parameters that follow it, so the ceiling is held
// here.
constexpr size_t kMaxRank = 8;
// The axis an operand grows into the result from.
constexpr int kBroadcastUnit = 1;
const char *const kOperandNames[kInputTensorCount] = {"input0", "input1"};

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// Whether every tensor carries a shape the checks below can index; a graph still guessing hands out -1 for a
// dimension it has not worked out yet.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !HasPositiveDims(tensor->shape());
  });
  return guessing == tensors.end();
}

// Numpy-style alignment: the shorter shape is padded on the left with the broadcast unit.
std::vector<int> PadLeft(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank - shape.size(), kBroadcastUnit);
  padded.insert(padded.end(), shape.begin(), shape.end());
  return padded;
}

// The widest of the shapes, which is the rank the operands are aligned to before they are compared.
size_t WidestRank(const std::array<const std::vector<int> *, kInputTensorCount> &shapes) {
  const auto widest = std::max_element(
    shapes.begin(), shapes.end(),
    [](const std::vector<int> *left, const std::vector<int> *right) { return left->size() < right->size(); });
  return (*widest)->size();
}

// The shape the device writes its verdicts into: the larger of the two operands on every axis, once both have
// been aligned to the rank of the wider one.
std::vector<int> BroadcastResult(const std::array<const std::vector<int> *, kInputTensorCount> &shapes, size_t rank) {
  std::vector<int> result(rank, kBroadcastUnit);
  for (const auto *shape : shapes) {
    const auto padded = PadLeft(*shape, rank);
    std::transform(padded.begin(), padded.end(), result.begin(), result.begin(),
                   [](int axis, int so_far) { return std::max(axis, so_far); });
  }
  return result;
}

// The first axis where an operand neither equals the broadcast result nor is the unit that grows into it, and the
// rank when every axis agrees.
size_t FirstIncompatibleAxis(const std::vector<int> &operand, const std::vector<int> &result) {
  std::vector<int> unresolved(operand.size());
  std::transform(operand.begin(), operand.end(), result.begin(), unresolved.begin(),
                 [](int axis, int target) { return axis == target ? kBroadcastUnit : axis; });
  const auto bad = std::find_if(unresolved.begin(), unresolved.end(), [](int axis) { return axis != kBroadcastUnit; });
  return static_cast<size_t>(bad - unresolved.begin());
}

// Reject an operand whose padded shape disagrees with the result on an axis the broadcast cannot explain.
int CheckOperandAxes(const char *name, const std::vector<int> &operand, const std::vector<int> &result, size_t rank) {
  const auto bad = FirstIncompatibleAxis(operand, result);
  if (bad < rank) {
    MS_LOG(ERROR) << "GreaterEqual " << name << " axis " << bad << " is " << operand[bad] << " against the result axis "
                  << result[bad] << ", which is not a broadcast of it.";
    return RET_ERROR;
  }
  return RET_OK;
}

// Report two shapes that a comparison of the shapes themselves turned down. The element counts are left out on
// purpose: two shapes can hold the same number of elements and still disagree, and counts would have the message
// contradict the test it reports.
int LogShapeDisagreement(const char *name, const std::vector<int> &got, const std::vector<int> &want) {
  const auto shared = std::min(got.size(), want.size());
  size_t dim = 0;
  while (dim < shared && got[dim] == want[dim]) {
    ++dim;
  }
  if (dim < shared) {
    MS_LOG(ERROR) << "GreaterEqual " << name << " holds " << got[dim] << " at dimension " << dim << " against the "
                  << want[dim] << " of the shape the two inputs broadcast to.";
  } else {
    MS_LOG(ERROR) << "GreaterEqual " << name << " has rank " << got.size() << " against the rank " << want.size()
                  << " of the shape the two inputs broadcast to.";
  }
  return RET_ERROR;
}

bool IsSupportedGreaterEqualDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  // The FT78 library runs the operator over 8-bit and 64-bit operands as well, and has no fp16 at all;
  // the widths are the ones its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes are final
// rather than trusted from creation. A shape that has not arrived holds nothing to settle or refuse, so an
// unsettled graph is left to the next Prepare and to Run, which verifies the same contract again.
int GreaterEqualDSPKernel::Prepare() {
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int GreaterEqualDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "GreaterEqual kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "GreaterEqual expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "GreaterEqual expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInput0Idx], in_tensors_[kInput1Idx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "GreaterEqual tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInput0Idx]->data_type();
  if (!IsSupportedGreaterEqualDtype(data_type)) {
    MS_LOG(ERROR) << "GreaterEqual unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device walks the two operands as one type, so it is told a single dtype and reads both buffers with it.
  if (in_tensors_[kInput1Idx]->data_type() != data_type) {
    MS_LOG(ERROR) << "GreaterEqual input1 dtype " << static_cast<int>(in_tensors_[kInput1Idx]->data_type())
                  << " against the input0 dtype " << static_cast<int>(data_type)
                  << "; the device reads both operands as one type.";
    return RET_ERROR;
  }
  // A comparison holds no width beyond a yes or a no, and the device writes one byte per element for it.
  if (out_tensors_[kOutputIdx]->data_type() != kNumberTypeBool) {
    MS_LOG(ERROR) << "GreaterEqual writes one byte per element, so the output dtype must be bool, got "
                  << static_cast<int>(out_tensors_[kOutputIdx]->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int GreaterEqualDSPKernel::CheckBroadcast() const {
  const auto &left = in_tensors_[kInput0Idx]->shape();
  const auto &right = in_tensors_[kInput1Idx]->shape();
  const std::array<const std::vector<int> *, kInputTensorCount> shapes = {&left, &right};
  const auto not_positive =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return !HasPositiveDims(*shape); });
  if (not_positive != shapes.end()) {
    MS_LOG(ERROR) << "GreaterEqual " << kOperandNames[static_cast<size_t>(not_positive - shapes.begin())]
                  << " has no axis at all, or one that is not positive.";
    return RET_ERROR;
  }
  const auto too_long =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return shape->size() > kMaxRank; });
  if (too_long != shapes.end()) {
    MS_LOG(ERROR) << "GreaterEqual " << kOperandNames[static_cast<size_t>(too_long - shapes.begin())] << " has rank "
                  << (*too_long)->size() << ", which does not fit the " << kMaxRank
                  << " dimensions the device packs into its parameter block.";
    return RET_ERROR;
  }
  const auto rank = WidestRank(shapes);
  const auto result = BroadcastResult(shapes, rank);
  for (size_t i = 0; i < shapes.size(); ++i) {
    if (CheckOperandAxes(kOperandNames[i], PadLeft(*shapes[i], rank), result, rank) != RET_OK) {
      return RET_ERROR;
    }
  }
  if (out_tensors_[kOutputIdx]->shape() != result) {
    return LogShapeDisagreement("output", out_tensors_[kOutputIdx]->shape(), result);
  }
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "GreaterEqual invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int GreaterEqualDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckBroadcast();
}

int GreaterEqualDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the
  // indices below and the dtype the device is handed are only safe once CheckSpecs has agreed.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input0 = in_tensors_[kInput0Idx];
  auto *input1 = in_tensors_[kInput1Idx];
  auto *output = out_tensors_[kOutputIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "GreaterEqualDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input0->data() == nullptr || input1->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "GreaterEqualDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(input0->data()),
                                                 allocator->GetDeviceMemPtr(input1->data()),
                                                 allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "GreaterEqualDSPKernel device pointer " << static_cast<size_t>(missing - pointers.begin())
                  << " is null.";
    return RET_ERROR;
  }
  // The device is handed the shapes as they are, and pads the shorter one itself, which is how the rank of the
  // wider operand is reached.
  std::array<std::vector<int>, kTensorCount> dims = {input0->shape(), input1->shape(), output->shape()};
  const int dtype = static_cast<int>(input0->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret =
    greater_equal_func(pointers[0], pointers[1], pointers[2], dims[0].data(), static_cast<int>(dims[0].size()),
                       dims[1].data(), static_cast<int>(dims[1].size()), dims[2].data(),
                       static_cast<int>(dims[2].size()), static_cast<unsigned int>(core_mask_), dtype, mtype);
  // greater_equal_func answers with the dsplib status codes; kSuccess is the one its siblings check, and reading
  // RET_OK here only ever agreed because both are zero.
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "GreaterEqualDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_GreaterEqual, DSPKernelCreator<GreaterEqualDSPKernel>)
// Integer comparisons are keyed by the width the device reads its operands as. They are registered for parity with
// the kernels the device library ships; a graph that reaches them with integer operands is served here.
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_GreaterEqual, DSPKernelCreator<GreaterEqualDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_GreaterEqual, DSPKernelCreator<GreaterEqualDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_GreaterEqual, DSPKernelCreator<GreaterEqualDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 and float64. The two widths the FT04 library does not run this operator over, so they
// stay unregistered there rather than fall through to a device call that has nothing behind it.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_GreaterEqual, DSPKernelCreator<GreaterEqualDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_GreaterEqual, DSPKernelCreator<GreaterEqualDSPKernel>)
#endif
}  // namespace mindspore::kernel
