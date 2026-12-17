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

#include "src/litert/kernel/dsp/kernel/lp_normalization.h"
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LpNormalization;

namespace mindspore::kernel {

namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
// The primitive carries no epsilon attribute; the norm stabilizer is fixed here.
constexpr float kEpsilon = 1e-5f;
constexpr int kInvalidDim = -1;
// The operator has no affine inputs; the device still reads gamma/beta per row, so the host
// stages the identity affine (gamma=1, beta=0).
constexpr float kFp32One = 1.0f;
constexpr float kFp32Zero = 0.0f;
constexpr uint16_t kFp16One = 0x3C00;
constexpr uint16_t kFp16Zero = 0x0000;
constexpr int kBatchCount = 1;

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

int AxisToPositive(int axis, int rank) { return axis < 0 ? axis + rank : axis; }

// Product of shape[begin, end); kInvalidDim on overflow or a non-positive span.
int SpanElements(const std::vector<int> &shape, int begin, int end) {
  int64_t product = 1;
  for (int i = begin; i < end; ++i) {
    if (shape[i] <= 0) {
      return kInvalidDim;
    }
    if (product > INT_MAX / shape[i]) {
      return kInvalidDim;
    }
    product *= shape[i];
  }
  return static_cast<int>(product);
}
}  // namespace

LpNormalizationDSPKernel::~LpNormalizationDSPKernel() { FreeAffineBuffers(); }

void LpNormalizationDSPKernel::FreeAffineBuffers() {
  if (allocator_ != nullptr) {
    if (gamma_buffer_ != nullptr) {
      allocator_->Free(gamma_buffer_);
    }
    if (beta_buffer_ != nullptr) {
      allocator_->Free(beta_buffer_);
    }
  }
  gamma_buffer_ = nullptr;
  beta_buffer_ = nullptr;
  affine_elems_ = 0;
}

int LpNormalizationDSPKernel::EnsureAffineBuffers(int channel, TypeId dtype) {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "LpNormalizationDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (gamma_buffer_ != nullptr && beta_buffer_ != nullptr && affine_elems_ == static_cast<size_t>(channel)) {
    return RET_OK;
  }
  FreeAffineBuffers();
  const size_t elem_size = lite::DataTypeSize(dtype);
  const size_t bytes = static_cast<size_t>(channel) * elem_size;
  if (bytes > static_cast<size_t>(MAX_MALLOC_SIZE)) {
    MS_LOG(ERROR) << "LpNormalizationDSPKernel affine buffer too large: " << bytes;
    return RET_ERROR;
  }
  gamma_buffer_ = allocator_->Malloc(bytes);
  beta_buffer_ = allocator_->Malloc(bytes);
  if (gamma_buffer_ == nullptr || beta_buffer_ == nullptr) {
    MS_LOG(ERROR) << "LpNormalizationDSPKernel allocate affine buffers failed.";
    FreeAffineBuffers();
    return RET_ERROR;
  }
  affine_elems_ = static_cast<size_t>(channel);
  if (dtype == kNumberTypeFloat16) {
    auto *gamma = static_cast<uint16_t *>(gamma_buffer_);
    auto *beta = static_cast<uint16_t *>(beta_buffer_);
    for (size_t i = 0; i < affine_elems_; ++i) {
      gamma[i] = kFp16One;
      beta[i] = kFp16Zero;
    }
  } else {
    auto *gamma = static_cast<float *>(gamma_buffer_);
    auto *beta = static_cast<float *>(beta_buffer_);
    for (size_t i = 0; i < affine_elems_; ++i) {
      gamma[i] = kFp32One;
      beta[i] = kFp32Zero;
    }
  }
  return RET_OK;
}

int LpNormalizationDSPKernel::CheckSpecs() { return CheckContract(false); }

int LpNormalizationDSPKernel::CheckRunPreconditions(LpDims *dims) const {
  if (CheckContract(true) != RET_OK) {
    return RET_ERROR;
  }
  return ResolveDims(dims);
}

int LpNormalizationDSPKernel::CheckContract(bool require_data) const {
  const int operands = CheckOperands(require_data);
  if (operands != RET_OK) {
    return operands;
  }
  const int dtypes = CheckDtypes();
  if (dtypes != RET_OK) {
    return dtypes;
  }
  LpDims dims;
  if (ResolveDims(&dims) != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (output->shape() != input->shape()) {
    MS_LOG(ERROR) << "lp_normalization output shape differs from input.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LpNormalizationDSPKernel::CheckOperands(bool require_data) const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "lp_normalization expects one input and one output.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "lp_normalization param is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "lp_normalization input/output tensor is null.";
    return RET_ERROR;
  }
  if (!require_data) {
    return RET_OK;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "lp_normalization tensor data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LpNormalizationDSPKernel::CheckDtypes() const {
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  const TypeId dtype = input->data_type();
  if (!IsSupportedDtype(dtype) || output->data_type() != dtype) {
    MS_LOG(ERROR) << "lp_normalization unsupported or mismatched dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  return RET_OK;
}

int LpNormalizationDSPKernel::ResolveDims(LpDims *dims) const {
  auto *input = in_tensors_[kInputIdx];
  const std::vector<int> shape = input->shape();
  const int rank = static_cast<int>(shape.size());
  if (rank <= 0) {
    MS_LOG(ERROR) << "lp_normalization input rank invalid.";
    return RET_ERROR;
  }
  if (param_->p_ <= 0) {
    MS_LOG(ERROR) << "lp_normalization p must be positive, got " << param_->p_;
    return RET_ERROR;
  }
  // The device normalizes each contiguous inner_size row; the operator's reduced axis has to be
  // the last axis for that row layout to line up with the shape.
  const int axis = AxisToPositive(param_->axis_, rank);
  if (axis < 0 || axis >= rank) {
    MS_LOG(ERROR) << "lp_normalization axis invalid: " << param_->axis_;
    return RET_ERROR;
  }
  if (axis != rank - 1) {
    MS_LOG(ERROR) << "lp_normalization only supports normalizing along the last axis, got axis=" << param_->axis_;
    return RET_ERROR;
  }
  dims->channel = SpanElements(shape, 0, rank - 1);
  dims->inner_size = shape[rank - 1];
  if (dims->channel <= 0 || dims->inner_size <= 0 || static_cast<int64_t>(dims->channel) * dims->inner_size > INT_MAX) {
    MS_LOG(ERROR) << "lp_normalization invalid dims.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LpNormalizationDSPKernel::Prepare() { return RET_OK; }

int LpNormalizationDSPKernel::Run() {
  LpDims dims;
  if (CheckRunPreconditions(&dims) != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  const TypeId dtype = input->data_type();
  if (EnsureAffineBuffers(dims.channel, dtype) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator_->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator_->GetDeviceMemPtr(output->data());
  const uint64_t gamma_ptr = allocator_->GetDeviceMemPtr(gamma_buffer_);
  const uint64_t beta_ptr = allocator_->GetDeviceMemPtr(beta_buffer_);
  if (input_ptr == 0 || output_ptr == 0 || gamma_ptr == 0 || beta_ptr == 0) {
    MS_LOG(ERROR) << "LpNormalizationDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const int dtype_code = static_cast<int>(dtype);
  const int mtype = static_cast<int>(GetMemType());
  int ret = lp_normalization_func(input_ptr, output_ptr, gamma_ptr, beta_ptr, kBatchCount, dims.channel,
                                  dims.inner_size, param_->p_, kEpsilon, core_mask_, dtype_code, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype_code << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LpNormalization, DSPKernelCreator<LpNormalizationDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LpNormalization, DSPKernelCreator<LpNormalizationDSPKernel>)
#endif
}  // namespace mindspore::kernel
