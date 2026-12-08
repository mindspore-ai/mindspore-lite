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

#include "src/litert/kernel/dsp/kernel/sub_grad.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SubGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kX1Idx = 1;
constexpr size_t kX2Idx = 2;
constexpr size_t kDx1Idx = 0;
constexpr size_t kDx2Idx = 1;
constexpr size_t kInputCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputCount = OUTPUT_TENSOR_SIZE_2;
constexpr size_t kTensorCount = kInputCount + kOutputCount;
constexpr size_t kMaxRank = 8;
constexpr int kBroadcastUnit = 1;
constexpr std::array<const char *, kTensorCount> kTensorNames = {"dy", "x1", "x2", "dx1", "dx2"};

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

bool IsShapeSafe(const std::vector<int> &shape) {
  if (shape.empty() || shape.size() > kMaxRank) {
    return false;
  }
  int64_t elements = 1;
  for (const int dim : shape) {
    if (dim <= 0 || elements > INT_MAX / dim) {
      return false;
    }
    elements *= dim;
  }
  return true;
}

bool ComputeBroadcastShape(const std::vector<int> &lhs, const std::vector<int> &rhs, std::vector<int> *result) {
  const size_t rank = std::max(lhs.size(), rhs.size());
  result->assign(rank, kBroadcastUnit);
  for (size_t i = 0; i < rank; ++i) {
    const int lhs_dim = i < rank - lhs.size() ? kBroadcastUnit : lhs[i - (rank - lhs.size())];
    const int rhs_dim = i < rank - rhs.size() ? kBroadcastUnit : rhs[i - (rank - rhs.size())];
    if (lhs_dim != rhs_dim && lhs_dim != kBroadcastUnit && rhs_dim != kBroadcastUnit) {
      return false;
    }
    (*result)[i] = std::max(lhs_dim, rhs_dim);
  }
  return true;
}

bool SameShape(const std::vector<int> &lhs, const std::vector<int> &rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (lhs[i] != rhs[i]) {
      return false;
    }
  }
  return true;
}
}  // namespace

int SubGradDSPKernel::ValidateTensorsAndDtypes() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SubGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputCount || out_tensors_.size() != kOutputCount) {
    MS_LOG(ERROR) << "SubGrad expects three inputs and two outputs.";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {
    in_tensors_[kDyIdx], in_tensors_[kX1Idx], in_tensors_[kX2Idx], out_tensors_[kDx1Idx], out_tensors_[kDx2Idx]};
  const auto missing = std::find(tensors.begin(), tensors.end(), nullptr);
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "SubGrad tensor " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto dtype = tensors.front()->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "SubGrad unsupported dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  const auto dtype_mismatch = std::find_if(
    tensors.begin(), tensors.end(), [dtype](const lite::Tensor *tensor) { return tensor->data_type() != dtype; });
  if (dtype_mismatch != tensors.end()) {
    const auto mismatch_idx = static_cast<size_t>(dtype_mismatch - tensors.begin());
    MS_LOG(ERROR) << "SubGrad tensor " << kTensorNames[mismatch_idx] << " dtype differs from dy.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SubGradDSPKernel::ValidateShapes() const {
  const std::array<std::pair<const char *, std::vector<int>>, 5> shapes = {{
    {"dy", in_tensors_[kDyIdx]->shape()},
    {"x1", in_tensors_[kX1Idx]->shape()},
    {"x2", in_tensors_[kX2Idx]->shape()},
    {"dx1", out_tensors_[kDx1Idx]->shape()},
    {"dx2", out_tensors_[kDx2Idx]->shape()},
  }};
  const auto invalid_shape =
    std::find_if(shapes.begin(), shapes.end(), [](const auto &item) { return !IsShapeSafe(item.second); });
  if (invalid_shape != shapes.end()) {
    MS_LOG(ERROR) << "SubGrad " << invalid_shape->first << " rank or dimensions are invalid.";
    return RET_ERROR;
  }
  std::vector<int> broadcast_shape;
  if (!ComputeBroadcastShape(shapes[1].second, shapes[2].second, &broadcast_shape) ||
      !SameShape(broadcast_shape, shapes[0].second)) {
    MS_LOG(ERROR) << "SubGrad x1/x2 broadcast shape must match dy.";
    return RET_ERROR;
  }
  if (!SameShape(shapes[3].second, shapes[1].second) || !SameShape(shapes[4].second, shapes[2].second)) {
    MS_LOG(ERROR) << "SubGrad output shape must match its corresponding input shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SubGradDSPKernel::ValidateContract() const {
  if (ValidateTensorsAndDtypes() != RET_OK) {
    return RET_ERROR;
  }
  return ValidateShapes();
}

int SubGradDSPKernel::CheckSpecs() { return ValidateContract(); }

int SubGradDSPKernel::Run() {
  if (ValidateContract() != RET_OK) {
    return RET_ERROR;
  }
  const auto has_null_data = [](const std::vector<lite::Tensor *> &tensors) {
    return std::any_of(tensors.begin(), tensors.end(),
                       [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  };
  if (has_null_data(in_tensors_) || has_null_data(out_tensors_)) {
    MS_LOG(ERROR) << "SubGrad input or output data is null.";
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "SubGradDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SubGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const auto *dy = in_tensors_[kDyIdx];
  const auto *dx1 = out_tensors_[kDx1Idx];
  const auto *dx2 = out_tensors_[kDx2Idx];
  const uint64_t dy_ptr = allocator->GetDeviceMemPtr(dy->data());
  const uint64_t dx1_ptr = allocator->GetDeviceMemPtr(dx1->data());
  const uint64_t dx2_ptr = allocator->GetDeviceMemPtr(dx2->data());
  if (dy_ptr == 0 || dx1_ptr == 0 || dx2_ptr == 0) {
    MS_LOG(ERROR) << "SubGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  auto dx1_shape = dx1->shape();
  auto dx2_shape = dx2->shape();
  auto dy_shape = dy->shape();
  const int ret = sub_grad_func(dy_ptr, dx1_ptr, dx2_ptr, dx1_shape.data(), static_cast<int>(dx1_shape.size()),
                                dx2_shape.data(), static_cast<int>(dx2_shape.size()), dy_shape.data(),
                                static_cast<int>(dy_shape.size()), static_cast<unsigned int>(core_mask_),
                                static_cast<int>(dy->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "SubGradDSPKernel run failed, ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SubGrad, DSPKernelCreator<SubGradDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SubGrad, DSPKernelCreator<SubGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
