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

#include "src/litert/kernel/dsp/kernel/where.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Where;

namespace mindspore::kernel {

constexpr size_t kConditionIdx = 0;
constexpr size_t kXIdx = 1;
constexpr size_t kYIdx = 2;
constexpr size_t kOutputIdx = 0;
constexpr size_t kMinDims = 1;
constexpr size_t kMaxDims = 8;
constexpr int kPadDim = 1;

static bool IsSupportedDataDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}

static bool CanBroadcast(const std::vector<int> &shape, const std::vector<int> &out_shape) {
  if (shape.size() > out_shape.size()) {
    return false;
  }
  const size_t offset = out_shape.size() - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    const int dim = shape[i];
    if (dim != out_shape[i + offset] && dim != kPadDim) {
      return false;
    }
  }
  return true;
}

static std::vector<int> PadShape(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank, kPadDim);
  const size_t offset = rank - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    padded[i + offset] = shape[i];
  }
  return padded;
}

int WhereDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "where expects three inputs and one output.";
    return RET_ERROR;
  }
  const auto *condition = in_tensors_[kConditionIdx];
  const auto *x = in_tensors_[kXIdx];
  const auto *y = in_tensors_[kYIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (condition == nullptr || x == nullptr || y == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "where input/output tensor is null.";
    return RET_ERROR;
  }
  // The SDK reads the condition as one byte per element, so only the bool form reaches this kernel.
  if (condition->data_type() != kNumberTypeBool) {
    MS_LOG(ERROR) << "where condition must be bool.";
    return RET_ERROR;
  }
  if (x->data_type() != y->data_type() || output->data_type() != x->data_type()) {
    MS_LOG(ERROR) << "where x, y and output must share one dtype.";
    return RET_ERROR;
  }
  if (!IsSupportedDataDtype(x->data_type())) {
    MS_LOG(ERROR) << "where unsupported data dtype: " << static_cast<int>(x->data_type());
    return RET_ERROR;
  }
  const auto &out_shape = output->shape();
  if (out_shape.size() < kMinDims || out_shape.size() > kMaxDims || output->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "where output rank or element num is invalid.";
    return RET_ERROR;
  }
  if (!CanBroadcast(condition->shape(), out_shape) || !CanBroadcast(x->shape(), out_shape) ||
      !CanBroadcast(y->shape(), out_shape)) {
    MS_LOG(ERROR) << "where input shape cannot broadcast to the output shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

int WhereDSPKernel::CheckRunPreconditions() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "WhereDSPKernel tensor count is invalid.";
    return RET_ERROR;
  }
  for (const auto *tensor : in_tensors_) {
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "WhereDSPKernel input tensor or data is null.";
      return RET_ERROR;
    }
  }
  const auto *output = out_tensors_[kOutputIdx];
  if (output == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "WhereDSPKernel output tensor or data is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDataDtype(output->data_type())) {
    MS_LOG(ERROR) << "WhereDSPKernel data dtype is unsupported: " << static_cast<int>(output->data_type());
    return RET_ERROR;
  }
  const auto &out_shape = output->shape();
  if (out_shape.size() < kMinDims || out_shape.size() > kMaxDims || output->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "WhereDSPKernel output rank or element num is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int WhereDSPKernel::Prepare() { return RET_OK; }

int WhereDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "WhereDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "WhereDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const std::array<const lite::Tensor *, INPUT_TENSOR_SIZE_3 + OUTPUT_TENSOR_SIZE_1> tensors = {
    in_tensors_[kConditionIdx], in_tensors_[kXIdx], in_tensors_[kYIdx], out_tensors_[kOutputIdx]};
  std::array<uint64_t, INPUT_TENSOR_SIZE_3 + OUTPUT_TENSOR_SIZE_1> device_ptrs{};
  std::transform(tensors.begin(), tensors.end(), device_ptrs.begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto missing = std::find_if(device_ptrs.begin(), device_ptrs.end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != device_ptrs.end()) {
    MS_LOG(ERROR) << "WhereDSPKernel device ptr is null at " << (missing - device_ptrs.begin()) << ".";
    return RET_ERROR;
  }

  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto x_dims = PadShape(in_tensors_[kXIdx]->shape(), out_shape.size());
  const auto y_dims = PadShape(in_tensors_[kYIdx]->shape(), out_shape.size());
  const auto cond_dims = PadShape(in_tensors_[kConditionIdx]->shape(), out_shape.size());
  const auto &out_dims = out_shape;
  const int num_dims = static_cast<int>(out_dims.size());
  const int dtype = static_cast<int>(out_tensors_[kOutputIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  // The framework orders inputs as (condition, x, y); the SDK wants (input0, input1, condition, output).
  const int ret = where_func(device_ptrs[kXIdx], device_ptrs[kYIdx], device_ptrs[kConditionIdx],
                             device_ptrs[INPUT_TENSOR_SIZE_3], x_dims.data(), y_dims.data(), cond_dims.data(),
                             out_dims.data(), num_dims, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeBool, PrimitiveType_Where, DSPKernelCreator<WhereDSPKernel>)
}  // namespace mindspore::kernel
