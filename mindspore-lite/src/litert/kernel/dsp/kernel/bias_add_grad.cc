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

#include "src/litert/kernel/dsp/kernel/bias_add_grad.h"

#include <algorithm>
#include <array>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BiasAddGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The bias gradient is a vector along the axis the reduction stops at, so it has one axis of its own.
constexpr size_t kOutputRank = 1;
const char *const kOperandNames[kTensorCount] = {"dy", "db"};

bool IsSupportedBiasAddGradDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  // The FT04 library carries a half-precision kernel; FT78 lists float32 alone for this operator, so the
  // width is registered only where a kernel exists behind it.
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}

// Whether the dy shape is one the device can reduce: non-empty, and holding a positive channel on its
// last axis, which is where the device reads the channel count from.
bool IsReducibleDy(const std::vector<int> &shape) {
  if (shape.empty()) {
    return false;
  }
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return bad == shape.end();
}

// The wrapper copies as many axes of dy as it is handed, so nothing on the host side trims a tall shape; the
// ceiling comes from the rest of the family, where every wrapper that can be read packs eight axes into its
// parameter block, and the device kernel behind bias_add_grad is a binary. A taller dy stays with the CPU
// kernel rather than resting on a fold the device may read wrongly.
constexpr size_t kMaxRank = 8;

// Whether every tensor carries a shape the checks below can index; see Prepare.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !IsReducibleDy(tensor->shape());
  });
  return guessing == tensors.end();
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes are final
// rather than trusted from creation. A shape that has not arrived holds nothing to settle or refuse, so an
// unsettled graph is left to the next Prepare and to Run, which verifies the same contract again.
int BiasAddGradDSPKernel::Prepare() {
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int BiasAddGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BiasAddGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "BiasAddGrad expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "BiasAddGrad expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "BiasAddGrad " << kOperandNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  auto *dy = in_tensors_[kInputIdx];
  auto *db = out_tensors_[kOutputIdx];
  if (!IsSupportedBiasAddGradDtype(dy->data_type())) {
    MS_LOG(ERROR) << "BiasAddGrad cannot run on the device over input dtype " << static_cast<int>(dy->data_type())
                  << ".";
    return RET_ERROR;
  }
  if (db->data_type() != dy->data_type()) {
    MS_LOG(ERROR) << "BiasAddGrad output dtype " << static_cast<int>(db->data_type())
                  << " differs from the input dtype " << static_cast<int>(dy->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BiasAddGradDSPKernel::CheckGeometry() const {
  auto *dy = in_tensors_[kInputIdx];
  auto *db = out_tensors_[kOutputIdx];
  const auto shape = dy->shape();
  if (!IsReducibleDy(shape)) {
    MS_LOG(ERROR) << "BiasAddGrad needs a non-empty dy with positive dims.";
    return RET_ERROR;
  }
  if (shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "BiasAddGrad cannot carry a rank " << shape.size() << " dy to the device, which this "
                  << "family of kernels keeps to " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  if (db->shape().size() != kOutputRank) {
    MS_LOG(ERROR) << "BiasAddGrad output has rank " << db->shape().size() << " against the rank " << kOutputRank
                  << " of the bias vector.";
    return RET_ERROR;
  }
  const auto channel = static_cast<int64_t>(shape[shape.size() - 1]);
  if (db->ElementsNum() != channel) {
    MS_LOG(ERROR) << "BiasAddGrad output holds " << db->ElementsNum() << " entries against the " << channel
                  << " channels of the dy.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BiasAddGradDSPKernel::CheckSpecs() {
  const int operands = CheckOperands();
  if (operands != RET_OK) {
    return operands;
  }
  return CheckGeometry();
}

int BiasAddGradDSPKernel::Run() {
  const int specs = CheckSpecs();
  if (specs != RET_OK) {
    return specs;
  }
  auto *dy = in_tensors_[kInputIdx];
  auto *db = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BiasAddGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (dy->data() == nullptr || db->data() == nullptr) {
    MS_LOG(ERROR) << "BiasAddGradDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t dy_ptr = allocator->GetDeviceMemPtr(dy->data());
  const uint64_t db_ptr = allocator->GetDeviceMemPtr(db->data());
  if (dy_ptr == 0 || db_ptr == 0) {
    MS_LOG(ERROR) << "BiasAddGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  // The shape travels as a mutable pointer, so it is taken off the tensor into storage this call owns.
  std::vector<int> dims = dy->shape();
  const int shape_size = static_cast<int>(dims.size());
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = bias_add_grad_func(dy_ptr, db_ptr, dims.data(), shape_size, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BiasAddGradDSPKernel run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BiasAddGrad, DSPKernelCreator<BiasAddGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16. The FT78 library lists float32 alone for this operator, so the width stays
// unregistered there rather than fall through to a device call that has nothing behind it.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BiasAddGrad, DSPKernelCreator<BiasAddGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
