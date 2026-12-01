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

#include "src/litert/kernel/dsp/kernel/minimum_grad.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_MinimumGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kX1Idx = 0;
constexpr size_t kX2Idx = 1;
constexpr size_t kDyIdx = 2;
constexpr size_t kDx1Idx = 0;
constexpr size_t kDx2Idx = 1;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_2;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The device packs eight axes per operand into its parameter block, so a wider tensor cannot be described to it.
constexpr size_t kMaxRank = 8;
constexpr int kBroadcastUnit = 1;
const char *const kTensorNames[kTensorCount] = {"x1", "x2", "dy", "dx1", "dx2"};

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// The axes of a shape, lifted so that the axes it does not have are the broadcast unit on the left. A fixed
// block rather than a vector on purpose: these helpers run again on every inference, and the vectors they
// used to build were five or six allocations a Run, for a result none of them keeps. What sits past the
// rank a helper reads is never looked at, so it stays the unit it was filled with.
using Axes = std::array<int, kMaxRank>;

Axes PadLeft(const std::vector<int> &shape, size_t rank) {
  Axes padded;
  padded.fill(kBroadcastUnit);
  const auto shift = static_cast<ptrdiff_t>(rank) - static_cast<ptrdiff_t>(shape.size());
  std::copy_n(shape.begin(), shape.size(), padded.begin() + shift);
  return padded;
}

// The shape the forward minimum produced, which is what both gradients are spread over before they are
// folded back into the operand each one belongs to, together with how deep that shape goes.
struct Widened {
  Axes axes;
  size_t rank;
};

Widened BroadcastResult(const std::vector<int> &left, const std::vector<int> &right) {
  const size_t rank = std::max(left.size(), right.size());
  Widened result{};
  result.axes.fill(kBroadcastUnit);
  result.rank = rank;
  const std::array<const std::vector<int> *, 2> shapes = {&left, &right};
  for (const auto *shape : shapes) {
    const auto padded = PadLeft(*shape, rank);
    std::transform(padded.begin(), padded.begin() + static_cast<ptrdiff_t>(rank), result.axes.begin(),
                   result.axes.begin(), [](int axis, int so_far) { return std::max(axis, so_far); });
  }
  return result;
}

// Whether a shape is a broadcast result axis for axis. It has to reach as deep as the result does: the
// device is told the rank beside the axes and reads the gradient across the whole result with it.
bool MatchesAxes(const std::vector<int> &shape, const Widened &result) {
  return shape.size() == result.rank && std::equal(shape.begin(), shape.end(), result.axes.begin());
}

// Whether the two forward operands describe a common shape at all. An axis has to agree with the other
// side or step aside as a single repeated element; {4,8} against {4,3} does neither, and taking the
// larger of each pair would name a result that neither operand can be spread over.
bool IsBroadcastPair(const std::vector<int> &left, const std::vector<int> &right) {
  const size_t rank = std::max(left.size(), right.size());
  const auto first = PadLeft(left, rank);
  const auto second = PadLeft(right, rank);
  for (size_t axis = 0; axis < rank; ++axis) {
    if (first[axis] != second[axis] && first[axis] != kBroadcastUnit && second[axis] != kBroadcastUnit) {
      return false;
    }
  }
  return true;
}

// The result lifted from its own rank to a deeper one: its axes keep their place at the right end of the
// wider window, which is the side a shape is aligned to them from.
Axes PadResult(const Widened &result, size_t rank) {
  Axes padded;
  padded.fill(kBroadcastUnit);
  std::copy_n(result.axes.begin(), result.rank, padded.begin() + static_cast<ptrdiff_t>(rank - result.rank));
  return padded;
}

// The first axis, once the operand is aligned to the result, on which it stops matching the result. Both
// sides are lifted to the deeper of the two ranks first: the four argument mismatch only bounds the range
// it reads from the first sequence, so an operand longer than the result would walk past the result's end.
size_t FirstMissingAxis(const std::vector<int> &shape, const Widened &result) {
  const size_t rank = std::max(shape.size(), result.rank);
  const auto padded = PadLeft(shape, rank);
  const auto aligned = PadResult(result, rank);
  const auto stop = padded.begin() + static_cast<ptrdiff_t>(rank);
  const auto first =
    std::mismatch(padded.begin(), stop, aligned.begin(), aligned.begin() + static_cast<ptrdiff_t>(rank));
  return static_cast<size_t>(std::distance(padded.begin(), first.first));
}

// The axis FirstMissingAxis reports can sit one past a shape that only differs in rank, so nothing here
// indexes the operand with it; what the two describe is how deep each of them goes and where they part.
void LogIncompatible(const char *name, size_t shape_rank, size_t result_rank, size_t bad_axis) {
  MS_LOG(ERROR) << "MinimumGrad " << name << " holds " << shape_rank << " ranks against the " << result_rank
                << " of the result shape, first divergence at axis " << bad_axis << ".";
}

bool IsSupportedMinimumGradDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1,
// and DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes
// are final rather than trusted from creation.
int MinimumGradDSPKernel::Prepare() { return CheckSpecs(); }

int MinimumGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "MinimumGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "MinimumGrad expects " << kInputTensorCount << " inputs (x1, x2, dy), got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "MinimumGrad expects " << kOutputTensorCount << " outputs (dx1, dx2), got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {
    in_tensors_[kX1Idx], in_tensors_[kX2Idx], in_tensors_[kDyIdx], out_tensors_[kDx1Idx], out_tensors_[kDx2Idx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "MinimumGrad " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kX1Idx]->data_type();
  if (!IsSupportedMinimumGradDtype(data_type)) {
    MS_LOG(ERROR) << "MinimumGrad unsupported dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for all five buffers, so they cannot differ in width.
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "MinimumGrad " << kTensorNames[static_cast<size_t>(mismatched - tensors.begin())] << " has dtype "
                  << static_cast<int>((*mismatched)->data_type()) << " against the x1 dtype "
                  << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int MinimumGradDSPKernel::CheckLayout() const {
  const auto &x1_shape = in_tensors_[kX1Idx]->shape();
  const auto &x2_shape = in_tensors_[kX2Idx]->shape();
  const auto &dy_shape = in_tensors_[kDyIdx]->shape();
  const std::array<const std::vector<int> *, kInputTensorCount> shapes = {&x1_shape, &x2_shape, &dy_shape};
  for (size_t i = 0; i < shapes.size(); ++i) {
    if (!HasPositiveDims(*shapes[i])) {
      MS_LOG(ERROR) << "MinimumGrad " << kTensorNames[i] << " has no axis at all, or one that is not positive.";
      return RET_ERROR;
    }
    if (shapes[i]->size() > kMaxRank) {
      MS_LOG(ERROR) << "MinimumGrad " << kTensorNames[i] << " has rank " << shapes[i]->size()
                    << ", which the device cannot describe.";
      return RET_ERROR;
    }
  }
  // The CPU refuses a pair with no result, so the device has to as well: handing it the larger of every
  // axis would read dx2 through a layout that was never there.
  if (!IsBroadcastPair(*shapes[kX1Idx], *shapes[kX2Idx])) {
    MS_LOG(ERROR) << "MinimumGrad " << kTensorNames[kX1Idx] << " and " << kTensorNames[kX2Idx]
                  << " share no broadcast shape.";
    return RET_ERROR;
  }
  const auto result = BroadcastResult(*shapes[kX1Idx], *shapes[kX2Idx]);
  // The device reads the incoming gradient across the whole result, one element per result element: dsplib only
  // ever hands it a gradient that already has the result shape, so anything narrower stays on the CPU.
  if (!MatchesAxes(*shapes[kDyIdx], result)) {
    LogIncompatible(kTensorNames[kDyIdx], shapes[kDyIdx]->size(), result.rank,
                    FirstMissingAxis(*shapes[kDyIdx], result));
    return RET_ERROR;
  }
  // The gradient of an operand is folded back into that operand's own layout, so each of the two results
  // is described by the forward input it belongs to rather than by the broadcast shape.
  const std::array<const std::vector<int> *, kOutputTensorCount> wanted = {shapes[kX1Idx], shapes[kX2Idx]};
  const auto &dx1_shape = out_tensors_[kDx1Idx]->shape();
  const auto &dx2_shape = out_tensors_[kDx2Idx]->shape();
  const std::array<const std::vector<int> *, kOutputTensorCount> given = {&dx1_shape, &dx2_shape};
  for (size_t i = 0; i < given.size(); ++i) {
    if (*given[i] != *wanted[i]) {
      MS_LOG(ERROR) << "MinimumGrad " << kTensorNames[kInputTensorCount + i] << " holds " << given[i]->size()
                    << " ranks against the " << (*wanted[i]).size() << " of " << kTensorNames[i] << ".";
      return RET_ERROR;
    }
  }
  const auto elems = std::accumulate(result.axes.begin(), result.axes.begin() + static_cast<ptrdiff_t>(result.rank),
                                     static_cast<int64_t>(1), std::multiplies<int64_t>());
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "MinimumGrad invalid result length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int MinimumGradDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckLayout();
}

int MinimumGradDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the
  // indices below and the ranks handed to the device are only safe once CheckSpecs has agreed.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "MinimumGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {
    in_tensors_[kX1Idx], in_tensors_[kX2Idx], in_tensors_[kDyIdx], out_tensors_[kDx1Idx], out_tensors_[kDx2Idx]};
  const auto without_data =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (without_data != tensors.end()) {
    MS_LOG(ERROR) << "MinimumGradDSPKernel " << kTensorNames[static_cast<size_t>(without_data - tensors.begin())]
                  << " has no data.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {};
  std::transform(tensors.begin(), tensors.end(), pointers.begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto unbacked = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (unbacked != pointers.end()) {
    MS_LOG(ERROR) << "MinimumGradDSPKernel " << kTensorNames[static_cast<size_t>(unbacked - pointers.begin())]
                  << " has no device address.";
    return RET_ERROR;
  }
  // The device folds each contribution into whatever the gradient buffer already holds instead of writing
  // over it, so the two gradients have to arrive empty. Every gradient kernel of this family does the same
  // for the same reason -- avg_pool_grad.cc and resize_grad.cc clear what the device adds into, and the
  // broadcast path of the CPU reference, fp32_grad/arithmetic_grad.c, memsets output0 and output1 before it
  // starts to accumulate. These are graph tensors, so their memory is whatever a previous holder left, not
  // fresh memory: without this the residue reads back as gradient.
  const std::array<lite::Tensor *, kOutputTensorCount> gradients = {out_tensors_[kDx1Idx], out_tensors_[kDx2Idx]};
  std::for_each(gradients.begin(), gradients.end(), [](lite::Tensor *gradient) {
    std::memset(gradient->MutableData(), 0,
                static_cast<size_t>(gradient->ElementsNum()) * lite::DataTypeSize(gradient->data_type()));
  });
  // Each operand is passed in its own rank; the device aligns the three by padding the shorter on the left.
  // What goes over is a copy the kernel owns rather than the tensors' own buffers: minimum_grad_func
  // takes int *, and a library that aligned in place would rewrite the shape the tensors still describe
  // themselves by, which every kernel after this one would then read.
  const auto &x1_shape = in_tensors_[kX1Idx]->shape();
  const auto &x2_shape = in_tensors_[kX2Idx]->shape();
  const auto &dy_shape = in_tensors_[kDyIdx]->shape();
  const std::array<const std::vector<int> *, kInputTensorCount> shapes = {&x1_shape, &x2_shape, &dy_shape};
  std::array<std::array<int, kMaxRank>, kInputTensorCount> described;
  for (size_t i = 0; i < shapes.size(); ++i) {
    described[i].fill(kBroadcastUnit);
    std::copy_n(shapes[i]->begin(), shapes[i]->size(), described[i].begin());
  }
  const int dtype = static_cast<int>(in_tensors_[kX1Idx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret =
    minimum_grad_func(pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], described[kX1Idx].data(),
                      static_cast<int>(shapes[kX1Idx]->size()), described[kX2Idx].data(),
                      static_cast<int>(shapes[kX2Idx]->size()), described[kDyIdx].data(),
                      static_cast<int>(shapes[kDyIdx]->size()), static_cast<unsigned int>(core_mask_), dtype, mtype);
  // minimum_grad_func answers with the dsplib status codes; kSuccess is what its siblings check, and
  // reading RET_OK here only ever agreed because both are zero.
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "MinimumGradDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_MinimumGrad, DSPKernelCreator<MinimumGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16. Where the two operands tie the device sends the gradient to dx2.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_MinimumGrad, DSPKernelCreator<MinimumGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
