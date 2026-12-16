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

#include "src/litert/kernel/dsp/kernel/mul_grad.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_MulGrad;

namespace mindspore::kernel {

namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kX1Idx = 1;
constexpr size_t kX2Idx = 2;
constexpr size_t kDx1Idx = 0;
constexpr size_t kDx2Idx = 1;
// The host wrapper packs the three shapes into dims arrays of at most 8 axes.
constexpr size_t kMaxRank = 8;

bool IsSupportedDtype(TypeId dtype) {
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

bool ShapeMatches(const lite::Tensor *tensor) {
  const auto shape = tensor->shape();
  if (shape.empty() || shape.size() > kMaxRank) {
    return false;
  }
  return std::none_of(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
}

// Copies a shape into a fixed 8-axis block and returns its rank; zeroes pad the unused tail so the
// wrapper's left-pad never reads uninitialized entries.
size_t FillDims(const std::vector<int> &shape, std::array<int, kMaxRank> *dims) {
  dims->fill(0);
  std::copy(shape.begin(), shape.end(), dims->begin());
  return shape.size();
}

// Numpy broadcast: each axis equals the other tensor's axis or is 1; a lower rank is padded with 1
// on the left. `out` carries the broadcast result.
bool BroadcastShapes(const std::vector<int> &lhs, const std::vector<int> &rhs, const std::vector<int> &out) {
  const size_t rank = std::max(lhs.size(), rhs.size());
  if (out.size() != rank) {
    return false;
  }
  for (size_t i = 0; i < rank; ++i) {
    const int a = i + lhs.size() >= rank ? lhs[i + lhs.size() - rank] : 1;
    const int b = i + rhs.size() >= rank ? rhs[i + rhs.size() - rank] : 1;
    const int expected = a == 1 ? b : a;
    if (a != b && a != 1 && b != 1) {
      return false;
    }
    if (out[i] != expected) {
      return false;
    }
  }
  return true;
}
}  // namespace

int MulGradDSPKernel::CheckSpecs() { return CheckContract(false); }

int MulGradDSPKernel::CheckRunPreconditions() { return CheckContract(true); }

int MulGradDSPKernel::CheckContract(bool require_data) const {
  const int operands = CheckOperands(require_data);
  if (operands != RET_OK) {
    return operands;
  }
  const int dtypes = CheckDtypes();
  if (dtypes != RET_OK) {
    return dtypes;
  }
  return CheckShapes();
}

int MulGradDSPKernel::CheckOperands(bool require_data) const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "mul_grad expects 3 inputs and 2 outputs.";
    return RET_ERROR;
  }
  const bool has_null_tensor =
    std::any_of(in_tensors_.begin(), in_tensors_.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; }) ||
    std::any_of(out_tensors_.begin(), out_tensors_.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (has_null_tensor) {
    MS_LOG(ERROR) << "mul_grad tensor is null.";
    return RET_ERROR;
  }
  if (!require_data) {
    return RET_OK;
  }
  const bool missing_data = std::any_of(in_tensors_.begin(), in_tensors_.end(),
                                        [](const lite::Tensor *tensor) { return tensor->data() == nullptr; }) ||
                            std::any_of(out_tensors_.begin(), out_tensors_.end(),
                                        [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (missing_data) {
    MS_LOG(ERROR) << "mul_grad tensor data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int MulGradDSPKernel::CheckDtypes() const {
  const TypeId dtype = in_tensors_[kDyIdx]->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "mul_grad unsupported dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  const bool input_mismatch = std::any_of(in_tensors_.begin(), in_tensors_.end(),
                                          [dtype](const lite::Tensor *tensor) { return tensor->data_type() != dtype; });
  if (input_mismatch) {
    MS_LOG(ERROR) << "mul_grad input dtype differs from dy dtype.";
    return RET_ERROR;
  }
  const bool output_mismatch =
    std::any_of(out_tensors_.begin(), out_tensors_.end(),
                [dtype](const lite::Tensor *tensor) { return tensor->data_type() != dtype; });
  if (output_mismatch) {
    MS_LOG(ERROR) << "mul_grad output dtype differs from dy dtype.";
    return RET_ERROR;
  }
  return RET_OK;
}

int MulGradDSPKernel::CheckShapes() const {
  const auto *dy = in_tensors_[kDyIdx];
  const auto *x1 = in_tensors_[kX1Idx];
  const auto *x2 = in_tensors_[kX2Idx];
  const auto *dx1 = out_tensors_[kDx1Idx];
  const auto *dx2 = out_tensors_[kDx2Idx];
  if (!ShapeMatches(dy) || !ShapeMatches(x1) || !ShapeMatches(x2)) {
    MS_LOG(ERROR) << "mul_grad input shape has an invalid rank or dim.";
    return RET_ERROR;
  }
  if (dx1->shape() != x1->shape() || dx2->shape() != x2->shape()) {
    MS_LOG(ERROR) << "mul_grad output shapes must match the corresponding input shapes.";
    return RET_ERROR;
  }
  // Only the standard numpy broadcast of x1/x2 for dy is accepted: the CPU infer forwards dy's
  // shape unchecked and picks its kernel by element count, so graphs whose dy is not the plain
  // broadcast result stay on the CPU instead of being handed to the device wrapper's own shape fold.
  if (!BroadcastShapes(x1->shape(), x2->shape(), dy->shape())) {
    MS_LOG(ERROR) << "mul_grad dy shape is not the broadcast of the two input shapes.";
    return RET_ERROR;
  }
  return RET_OK;
}

int MulGradDSPKernel::Prepare() { return RET_OK; }

int MulGradDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "MulGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *dy = in_tensors_[kDyIdx];
  auto *x1 = in_tensors_[kX1Idx];
  auto *x2 = in_tensors_[kX2Idx];
  auto *dx1 = out_tensors_[kDx1Idx];
  auto *dx2 = out_tensors_[kDx2Idx];
  const uint64_t dy_ptr = allocator->GetDeviceMemPtr(dy->data());
  const uint64_t dx1_ptr = allocator->GetDeviceMemPtr(dx1->data());
  const uint64_t dx2_ptr = allocator->GetDeviceMemPtr(dx2->data());
  const uint64_t x1_ptr = allocator->GetDeviceMemPtr(x1->data());
  const uint64_t x2_ptr = allocator->GetDeviceMemPtr(x2->data());
  if (dy_ptr == 0 || dx1_ptr == 0 || dx2_ptr == 0 || x1_ptr == 0 || x2_ptr == 0) {
    MS_LOG(ERROR) << "MulGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  // The wrapper only reads the dims it is handed and pads into its own 8-axis buffers; the fixed
  // arrays avoid per-Run heap allocations on this hot path.
  std::array<int, kMaxRank> x1_dims{};
  std::array<int, kMaxRank> x2_dims{};
  std::array<int, kMaxRank> dy_dims{};
  const size_t x1_rank = FillDims(x1->shape(), &x1_dims);
  const size_t x2_rank = FillDims(x2->shape(), &x2_dims);
  const size_t dy_rank = FillDims(dy->shape(), &dy_dims);
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret =
    mul_grad_func(dy_ptr, dx1_ptr, dx2_ptr, x1_ptr, x2_ptr, x1_dims.data(), static_cast<int>(x1_rank), x2_dims.data(),
                  static_cast<int>(x2_rank), dy_dims.data(), static_cast<int>(dy_rank), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_MulGrad, DSPKernelCreator<MulGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_MulGrad, DSPKernelCreator<MulGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
