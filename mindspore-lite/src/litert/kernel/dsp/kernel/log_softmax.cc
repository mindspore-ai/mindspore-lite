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

#include "src/litert/kernel/dsp/kernel/log_softmax.h"
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "src/common/utils.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LogSoftmax;

namespace mindspore::kernel {

constexpr int kInIdx = 0;
constexpr int kOutIdx = 0;
constexpr int kMaxDim = 5;

static bool IsSupportedLogSoftmaxDtype(TypeId dtype) {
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

// Only -1 is normalized to the last axis; other values must be non-negative (same as the CPU kernel).
static int ResolveAxis(int axis, int rank) { return axis == -1 ? rank - 1 : axis; }

LogSoftmaxDSPKernel::~LogSoftmaxDSPKernel() { FreeBuffer(); }

void LogSoftmaxDSPKernel::FreeBuffer() {
  if (allocator_ != nullptr && sum_data_buffer_ != nullptr) {
    allocator_->Free(sum_data_buffer_);
    sum_data_buffer_ = nullptr;
  }
}

int LogSoftmaxDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "log_softmax expects one input and one output.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "log_softmax param is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "log_softmax input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedLogSoftmaxDtype(output->data_type()) || input->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "log_softmax unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const auto &shape = input->shape();
  const int rank = static_cast<int>(shape.size());
  if (rank <= 0 || rank > kMaxDim) {
    MS_LOG(ERROR) << "log_softmax input rank invalid: " << rank;
    return RET_ERROR;
  }
  const int axis = ResolveAxis(param_->axis_, rank);
  if (axis < 0 || axis >= rank) {
    MS_LOG(ERROR) << "log_softmax axis invalid: " << param_->axis_;
    return RET_ERROR;
  }
  if (output->ElementsNum() != input->ElementsNum() || input->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "log_softmax input/output element num mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LogSoftmaxDSPKernel::InitBuffer(size_t elem_size, size_t count) {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (sum_data_buffer_ != nullptr && sum_data_elems_ == count) {
    return RET_OK;
  }
  FreeBuffer();
  sum_data_elems_ = count;
  sum_data_buffer_ = allocator_->Malloc(count * elem_size);
  if (sum_data_buffer_ == nullptr) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel allocate sum_data failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LogSoftmaxDSPKernel::CheckRunPreconditions(int *axis) {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel param is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1 ||
      in_tensors_[kInIdx] == nullptr || out_tensors_[kOutIdx] == nullptr) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel input/output tensor invalid.";
    return RET_ERROR;
  }
  const auto &shape = in_tensors_[kInIdx]->shape();
  const int rank = static_cast<int>(shape.size());
  *axis = ResolveAxis(param_->axis_, rank);
  if (rank <= 0 || rank > kMaxDim || *axis < 0 || *axis >= rank) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel invalid shape or axis.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LogSoftmaxDSPKernel::Prepare() { return RET_OK; }

int LogSoftmaxDSPKernel::Run() {
  int axis = 0;
  if (CheckRunPreconditions(&axis) != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  const auto &shape = input->shape();
  const int n_dim = static_cast<int>(shape.size());
  int64_t outter_size = 1;
  int64_t axis_size = shape[axis];
  int64_t inner_size = 1;
  for (int i = 0; i < axis; ++i) {
    outter_size *= shape[i];
  }
  for (int i = axis + 1; i < n_dim; ++i) {
    inner_size *= shape[i];
  }
  const int64_t sum_data_elems = outter_size * inner_size;
  if (axis_size <= 0 || sum_data_elems <= 0 || sum_data_elems > INT32_MAX) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel invalid shape params.";
    return RET_ERROR;
  }
  if (InitBuffer(lite::DataTypeSize(output->data_type()), static_cast<size_t>(sum_data_elems)) != RET_OK) {
    return RET_ERROR;
  }

  uint64_t in_ptr = allocator_->GetDeviceMemPtr(input->data());
  uint64_t out_ptr = allocator_->GetDeviceMemPtr(output->data());
  uint64_t sum_ptr = allocator_->GetDeviceMemPtr(sum_data_buffer_);
  if (in_ptr == 0 || out_ptr == 0 || sum_ptr == 0) {
    MS_LOG(ERROR) << "LogSoftmaxDSPKernel device ptr is null.";
    return RET_ERROR;
  }

  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = log_softmax_func(in_ptr, out_ptr, sum_ptr, axis, n_dim, static_cast<int>(inner_size),
                             static_cast<int>(outter_size), static_cast<int>(axis_size), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LogSoftmax, DSPKernelCreator<LogSoftmaxDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LogSoftmax, DSPKernelCreator<LogSoftmaxDSPKernel>)
#endif
}  // namespace mindspore::kernel
