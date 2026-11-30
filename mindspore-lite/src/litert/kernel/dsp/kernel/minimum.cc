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

#include "src/litert/kernel/dsp/kernel/minimum.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Minimum;

namespace mindspore::kernel {
namespace {
constexpr size_t kInput0Idx = 0;
constexpr size_t kInput1Idx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// armc minimum_func lays the three shapes out in a parameter block that holds this many axes for each of them, and
// refuses anything longer.
constexpr size_t kMaxRank = 8;
// The axis an operand grows into the result from when it is aligned to the wider one.
constexpr int kBroadcastUnit = 1;
const char *const kOperandNames[kInputTensorCount] = {"input0", "input1"};

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// The axes of a shape, lifted to the rank they are compared at: the axes a shape does not have are the
// broadcast unit on the left. A fixed block rather than a vector on purpose -- these helpers are gone
// through again on every inference, and the vectors they used to build were half a dozen allocations a Run
// for a result none of them keeps. What sits past the rank is never looked at, so it stays the unit it was
// filled with.
using Axes = std::array<int, kMaxRank>;

Axes PadLeft(const std::vector<int> &shape, size_t rank) {
  Axes padded;
  padded.fill(kBroadcastUnit);
  const auto shift = static_cast<ptrdiff_t>(rank) - static_cast<ptrdiff_t>(shape.size());
  std::copy_n(shape.begin(), shape.size(), padded.begin() + shift);
  return padded;
}

// The shape the two operands broadcast to, and how deep it goes.
struct Widened {
  Axes axes;
  size_t rank;
};

// The widest of the shapes, which is the rank the operands are aligned to before they are compared.
size_t WidestRank(const std::array<const std::vector<int> *, kInputTensorCount> &shapes) {
  const auto widest = std::max_element(
    shapes.begin(), shapes.end(),
    [](const std::vector<int> *left, const std::vector<int> *right) { return left->size() < right->size(); });
  return (*widest)->size();
}

// The shape the device writes its results into: the larger of the two operands on every axis, once both have
// been aligned to the rank of the wider one. Which value wins on an axis is a layout question, so it reads
// the same here as it does for the operators that keep the larger element.
Widened BroadcastResult(const std::array<const std::vector<int> *, kInputTensorCount> &shapes, size_t rank) {
  Widened result{};
  result.axes.fill(kBroadcastUnit);
  result.rank = rank;
  for (const auto *shape : shapes) {
    const auto padded = PadLeft(*shape, rank);
    std::transform(padded.begin(), padded.begin() + static_cast<ptrdiff_t>(rank), result.axes.begin(),
                   result.axes.begin(), [](int axis, int so_far) { return std::max(axis, so_far); });
  }
  return result;
}

// Whether a shape is a broadcast result axis for axis. It has to reach as deep as the result does, which is
// the rank the device is told along with the axes.
bool MatchesAxes(const std::vector<int> &shape, const Widened &result) {
  return shape.size() == result.rank && std::equal(shape.begin(), shape.end(), result.axes.begin());
}

// The first axis where an operand neither equals the broadcast result nor is the unit that grows into it, and
// the rank when every axis agrees.
size_t FirstIncompatibleAxis(const Axes &operand, const Widened &result, size_t rank) {
  Axes unresolved;
  unresolved.fill(kBroadcastUnit);
  std::transform(operand.begin(), operand.begin() + static_cast<ptrdiff_t>(rank), result.axes.begin(),
                 unresolved.begin(), [](int axis, int target) { return axis == target ? kBroadcastUnit : axis; });
  const auto bad = std::find_if(unresolved.begin(), unresolved.begin() + static_cast<ptrdiff_t>(rank),
                                [](int axis) { return axis != kBroadcastUnit; });
  return static_cast<size_t>(std::distance(unresolved.begin(), bad));
}

// Reject an operand whose padded shape disagrees with the result on an axis the broadcast cannot explain.
int CheckOperandAxes(const char *name, const Axes &operand, const Widened &result, size_t rank) {
  const auto bad = FirstIncompatibleAxis(operand, result, rank);
  if (bad < rank) {
    MS_LOG(ERROR) << "Minimum " << name << " axis " << bad << " is " << operand[bad] << " against the result axis "
                  << result.axes[bad] << ", which is not a broadcast of it.";
    return RET_ERROR;
  }
  return RET_OK;
}

// Report a shape the broadcast of the two inputs does not describe: the depth of the two if they do not
// reach as far, the dimension where they part if they do. Element counts are left out on purpose: two
// shapes can hold the same number of elements and still disagree, and counts would have the message
// contradict the test it reports.
int LogShapeDisagreement(const char *name, const std::vector<int> &got, const Widened &want) {
  if (got.size() != want.rank) {
    MS_LOG(ERROR) << "Minimum " << name << " has rank " << got.size() << " against the rank " << want.rank
                  << " of the shape the two inputs broadcast to.";
    return RET_ERROR;
  }
  const auto part = std::mismatch(got.begin(), got.end(), want.axes.begin());
  const auto dim = static_cast<size_t>(std::distance(got.begin(), part.first));
  MS_LOG(ERROR) << "Minimum " << name << " holds " << got[dim] << " at dimension " << dim << " against the "
                << want.axes[dim] << " of the shape the two inputs broadcast to.";
  return RET_ERROR;
}

bool IsSupportedMinimumDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  // The FT78 library runs minimum over 8-bit and 64-bit operands as well, and has no fp16 at all; the
  // widths are the ones its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int MinimumDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Minimum kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Minimum expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Minimum expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInput0Idx], in_tensors_[kInput1Idx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Minimum tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInput0Idx]->data_type();
  if (!IsSupportedMinimumDtype(data_type)) {
    MS_LOG(ERROR) << "Minimum unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device walks the two operands as one type, so it is told a single dtype and reads both buffers with it.
  if (in_tensors_[kInput1Idx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Minimum input1 dtype " << static_cast<int>(in_tensors_[kInput1Idx]->data_type())
                  << " against the input0 dtype " << static_cast<int>(data_type)
                  << "; the device reads both operands as one type.";
    return RET_ERROR;
  }
  // The device writes the smaller of the two operands back in the width it read them with, so the output
  // shares their dtype. Nothing of the comparison kind is produced here.
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Minimum output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the device writes the smaller operand in the width it read them with.";
    return RET_ERROR;
  }
  return RET_OK;
}

int MinimumDSPKernel::CheckBroadcast() const {
  const auto &left = in_tensors_[kInput0Idx]->shape();
  const auto &right = in_tensors_[kInput1Idx]->shape();
  const std::array<const std::vector<int> *, kInputTensorCount> shapes = {&left, &right};
  const auto not_positive =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return !HasPositiveDims(*shape); });
  if (not_positive != shapes.end()) {
    MS_LOG(ERROR) << "Minimum " << kOperandNames[static_cast<size_t>(not_positive - shapes.begin())]
                  << " has no axis at all, or one that is not positive.";
    return RET_ERROR;
  }
  const auto too_long =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return shape->size() > kMaxRank; });
  if (too_long != shapes.end()) {
    MS_LOG(ERROR) << "Minimum " << kOperandNames[static_cast<size_t>(too_long - shapes.begin())] << " has rank "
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
  if (!MatchesAxes(out_tensors_[kOutputIdx]->shape(), result)) {
    return LogShapeDisagreement("output", out_tensors_[kOutputIdx]->shape(), result);
  }
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "Minimum invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int MinimumDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckBroadcast();
}

int MinimumDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may
  // skip Prepare, so the geometry is settled again before any pointer goes over -- the same way
  // div_grad.cc:196-200 handles it. CheckSpecs covers the tensor counts, so the indices below are its
  // to hand out.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input0 = in_tensors_[kInput0Idx];
  auto *input1 = in_tensors_[kInput1Idx];
  auto *output = out_tensors_[kOutputIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "MinimumDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input0->data() == nullptr || input1->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "MinimumDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(input0->data()),
                                                 allocator->GetDeviceMemPtr(input1->data()),
                                                 allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "MinimumDSPKernel device pointer " << static_cast<size_t>(missing - pointers.begin())
                  << " is null.";
    return RET_ERROR;
  }
  // The device is handed the shapes as they are, and pads the shorter one itself, which is how the rank of the
  // wider operand is reached. The blocks are read no further than the rank given beside them, so what sits
  // past that is filled with the unit and never reaches the parameter block. A tensor describes its axes by
  // value, so each is bound once here rather than copied a second time into the block that goes over.
  const auto &shape0 = input0->shape();
  const auto &shape1 = input1->shape();
  const auto &result_shape = output->shape();
  const std::array<const std::vector<int> *, kTensorCount> shapes = {&shape0, &shape1, &result_shape};
  std::array<Axes, kTensorCount> described = {};
  std::transform(shapes.begin(), shapes.end(), described.begin(), [](const std::vector<int> *shape) {
    Axes axes;
    axes.fill(kBroadcastUnit);
    std::copy_n(shape->begin(), shape->size(), axes.begin());
    return axes;
  });
  const int dtype = static_cast<int>(input0->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = minimum_func(
    pointers[0], pointers[1], pointers[2], described[kInput0Idx].data(), static_cast<int>(shapes[kInput0Idx]->size()),
    described[kInput1Idx].data(), static_cast<int>(shapes[kInput1Idx]->size()), described[kOutputIdx].data(),
    static_cast<int>(shapes[kOutputIdx]->size()), static_cast<unsigned int>(core_mask_), dtype, mtype);
  // minimum_func answers with the dsplib status codes; kSuccess is what its siblings check, and reading
  // RET_OK here only ever agreed because both are zero.
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "MinimumDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Minimum, DSPKernelCreator<MinimumDSPKernel>)
// Integer operands are keyed by their own width, which is also the width the chosen operand comes back in. They are
// registered for parity with the kernels the device library ships; a graph that reaches them with integer operands is
// served here.
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Minimum, DSPKernelCreator<MinimumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Minimum, DSPKernelCreator<MinimumDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Minimum, DSPKernelCreator<MinimumDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 and float64. The two widths the FT04 library does not spread a minimum over, so they
// stay unregistered there rather than fall through to a device call that has nothing behind it.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Minimum, DSPKernelCreator<MinimumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Minimum, DSPKernelCreator<MinimumDSPKernel>)
#endif
}  // namespace mindspore::kernel
