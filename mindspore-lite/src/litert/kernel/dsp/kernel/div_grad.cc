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

#include "src/litert/kernel/dsp/kernel/div_grad.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DivGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kX1Idx = 1;
constexpr size_t kX2Idx = 2;
constexpr size_t kDx1Idx = 0;
constexpr size_t kDx2Idx = 1;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_2;
// Slots of the pointer table the device call is assembled from, in the order the armc function wants them.
constexpr size_t kDyPtr = 0;
constexpr size_t kX1Ptr = 1;
constexpr size_t kX2Ptr = 2;
constexpr size_t kDx1Ptr = 3;
constexpr size_t kDx2Ptr = 4;
// armc div_grad_func keeps the three shapes in arrays of this rank and refuses anything longer. The axes an
// operand leaves out are folded by a reduction that records at most the same number of axes, so the rank
// bound covers both limits at once.
constexpr size_t kMaxRank = 8;
// An axis an operand does not carry broadcasts into the result from this value.
constexpr int kBroadcastUnit = 1;

constexpr std::array<const char *, kInputTensorCount> kOperandNames = {"dy", "x1", "x2"};

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return bad == shape.end();
}

// Numpy-style alignment: the shorter shape is padded on the left with the broadcast unit.
std::vector<int> PadLeft(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank - shape.size(), kBroadcastUnit);
  padded.insert(padded.end(), shape.begin(), shape.end());
  return padded;
}

// The first axis where an operand neither equals the broadcast result nor is the unit that grows into it,
// and the rank when every axis agrees.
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
    MS_LOG(ERROR) << "DivGrad " << name << " axis " << bad << " is " << operand[bad] << " against the dy axis "
                  << result[bad] << ", which is not a broadcast of it.";
    return RET_ERROR;
  }
  return RET_OK;
}

// Report two shapes that a comparison of the shapes themselves turned down. The element counts are left out on
// purpose: two shapes can hold the same number of elements and still disagree, and counts would have the
// message contradict the test it reports.
int LogShapeDisagreement(const char *name, const std::vector<int> &got, const std::vector<int> &want) {
  const auto shared = std::min(got.size(), want.size());
  size_t dim = 0;
  while (dim < shared && got[dim] == want[dim]) {
    ++dim;
  }
  if (dim < shared) {
    MS_LOG(ERROR) << "DivGrad " << name << " holds " << got[dim] << " at dimension " << dim << " against the "
                  << want[dim] << " of its operand.";
  } else {
    MS_LOG(ERROR) << "DivGrad " << name << " has rank " << got.size() << " against the rank " << want.size()
                  << " of its operand.";
  }
  return RET_ERROR;
}
}  // namespace

int DivGradDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "DivGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "DivGrad expects " << kInputTensorCount << " inputs (dy, x1, x2), got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "DivGrad expects " << kOutputTensorCount << " outputs (dx1, dx2), got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kInputTensorCount + kOutputTensorCount> tensors = {
    in_tensors_[kDyIdx], in_tensors_[kX1Idx], in_tensors_[kX2Idx], out_tensors_[kDx1Idx], out_tensors_[kDx2Idx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "DivGrad tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kDyIdx]->data_type();
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "DivGrad tensor " << static_cast<size_t>(mismatched - tensors.begin()) << " has dtype "
                  << (*mismatched)->data_type() << " against the dy dtype " << data_type << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int DivGradDSPKernel::CheckBroadcast() const {
  const auto &dy_shape = in_tensors_[kDyIdx]->shape();
  const auto &x1_shape = in_tensors_[kX1Idx]->shape();
  const auto &x2_shape = in_tensors_[kX2Idx]->shape();
  const std::array<const std::vector<int> *, kInputTensorCount> shapes = {&dy_shape, &x1_shape, &x2_shape};
  const auto not_positive =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return !HasPositiveDims(*shape); });
  if (not_positive != shapes.end()) {
    MS_LOG(ERROR) << "DivGrad " << kOperandNames[static_cast<size_t>(not_positive - shapes.begin())]
                  << " has a dimension that is not positive.";
    return RET_ERROR;
  }
  const auto too_long =
    std::find_if(shapes.begin(), shapes.end(), [](const std::vector<int> *shape) { return shape->size() > kMaxRank; });
  if (too_long != shapes.end()) {
    MS_LOG(ERROR) << "DivGrad " << kOperandNames[static_cast<size_t>(too_long - shapes.begin())] << " has rank "
                  << (*too_long)->size() << ", which does not fit the " << kMaxRank
                  << " dimensions the device packs into its parameter block.";
    return RET_ERROR;
  }
  const auto widest = std::max_element(
    shapes.begin(), shapes.end(),
    [](const std::vector<int> *left, const std::vector<int> *right) { return left->size() < right->size(); });
  const size_t rank = (*widest)->size();
  const auto dy_padded = PadLeft(dy_shape, rank);
  if (CheckOperandAxes("x1", PadLeft(x1_shape, rank), dy_padded, rank) != RET_OK) {
    return RET_ERROR;
  }
  if (CheckOperandAxes("x2", PadLeft(x2_shape, rank), dy_padded, rank) != RET_OK) {
    return RET_ERROR;
  }
  if (out_tensors_[kDx1Idx]->shape() != x1_shape) {
    return LogShapeDisagreement("dx1", out_tensors_[kDx1Idx]->shape(), x1_shape);
  }
  if (out_tensors_[kDx2Idx]->shape() != x2_shape) {
    return LogShapeDisagreement("dx2", out_tensors_[kDx2Idx]->shape(), x2_shape);
  }
  return RET_OK;
}

int DivGradDSPKernel::ResolveGeometry() const {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return CheckBroadcast();
}

int DivGradDSPKernel::Prepare() { return ResolveGeometry(); }

int DivGradDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int DivGradDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "DivGrad DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "DivGrad DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *dy = in_tensors_[kDyIdx];
  const auto *x1 = in_tensors_[kX1Idx];
  const auto *x2 = in_tensors_[kX2Idx];
  const auto *dx1 = out_tensors_[kDx1Idx];
  const auto *dx2 = out_tensors_[kDx2Idx];
  constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
  const std::array<std::pair<const char *, const lite::Tensor *>, kTensorCount> tensors = {
    std::make_pair("dy", dy), std::make_pair("x1", x1), std::make_pair("x2", x2), std::make_pair("dx1", dx1),
    std::make_pair("dx2", dx2)};
  std::array<uint64_t, kTensorCount> device_ptrs{};
  std::transform(tensors.begin(), tensors.end(), device_ptrs.begin(),
                 [&allocator](const std::pair<const char *, const lite::Tensor *> &item) {
                   return allocator->GetDeviceMemPtr(item.second->data());
                 });
  const auto missing = std::find_if(device_ptrs.begin(), device_ptrs.end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != device_ptrs.end()) {
    MS_LOG(ERROR) << "DivGrad " << tensors[static_cast<size_t>(missing - device_ptrs.begin())].first
                  << " device ptr is null.";
    return RET_ERROR;
  }

  auto x1_shape = x1->shape();
  auto x2_shape = x2->shape();
  auto dy_shape = dy->shape();
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = div_grad_func(device_ptrs[kDyPtr], device_ptrs[kDx1Ptr], device_ptrs[kDx2Ptr], device_ptrs[kX1Ptr],
                                device_ptrs[kX2Ptr], x1_shape.data(), static_cast<int>(x1_shape.size()),
                                x2_shape.data(), static_cast<int>(x2_shape.size()), dy_shape.data(),
                                static_cast<int>(dy_shape.size()), static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "DivGrad run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_DivGrad, DSPKernelCreator<DivGradDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_DivGrad, DSPKernelCreator<DivGradDSPKernel>)
#endif
// FT78 gives the device only the float32 form of this operator, which the unconditional registration above
// already covers, so there is no SUPPORT_FT78 branch here.
}  // namespace mindspore::kernel
