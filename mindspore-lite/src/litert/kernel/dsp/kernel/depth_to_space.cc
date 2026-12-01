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

#include "src/litert/kernel/dsp/kernel/depth_to_space.h"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DepthToSpace;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
// The shape the DSP reads is the four extents of the input, in the order it walks them.
constexpr size_t kTensorRank = 4;
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
// Which of the channels of a block goes to which output cell. The parameter names them the way the CPU
// kernel does, and the DSP reads the same two numbers.
constexpr int32_t kModeDcr = 0;
constexpr int32_t kModeCrd = 1;
constexpr int32_t kSingletonBlock = 1;

bool IsSupportedDtype(TypeId dtype) {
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
}  // namespace

const lite::Tensor *DepthToSpaceDSPKernel::Input() const {
  return in_tensors_.size() > kInIdx ? in_tensors_[kInIdx] : nullptr;
}

const lite::Tensor *DepthToSpaceDSPKernel::Output() const {
  return out_tensors_.size() > kOutIdx ? out_tensors_[kOutIdx] : nullptr;
}

int DepthToSpaceDSPKernel::Prepare() {
  param_ = reinterpret_cast<DepthToSpaceParameter *>(op_parameter_);
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return CheckGeometry();
}

int DepthToSpaceDSPKernel::CheckSpecs() { return Prepare(); }

int64_t DepthToSpaceDSPKernel::BlockedOutSize(int in_size, int block_size) {
  return static_cast<int64_t>(in_size) * block_size;
}

int DepthToSpaceDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "DepthToSpace takes one tensor, got " << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "DepthToSpace writes one tensor, got " << out_tensors_.size() << " outputs.";
    return RET_ERROR;
  }
  if (Input() == nullptr || Output() == nullptr) {
    MS_LOG(ERROR) << "DepthToSpace tensor is null.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "DepthToSpace parameter is null.";
    return RET_ERROR;
  }
  const auto dtype = Input()->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "DepthToSpace input type " << static_cast<int>(dtype) << " has no DSP kernel.";
    return RET_ERROR;
  }
  // depth_to_space_func moves elements of one width between two tensors, so both have to be of one type.
  if (Output()->data_type() != dtype) {
    MS_LOG(ERROR) << "DepthToSpace output type differs from the input type.";
    return RET_ERROR;
  }
  if (param_->mode_ != kModeDcr && param_->mode_ != kModeCrd) {
    MS_LOG(ERROR) << "DepthToSpace mode " << param_->mode_ << " is neither DCR nor CRD.";
    return RET_ERROR;
  }
  if (param_->block_size_ < kSingletonBlock) {
    MS_LOG(ERROR) << "DepthToSpace block size " << param_->block_size_ << " is not positive.";
    return RET_ERROR;
  }
  return RET_OK;
}

int DepthToSpaceDSPKernel::CheckGeometry() const {
  auto *input = Input();
  auto *output = Output();
  if (input->shape().size() != kTensorRank || output->shape().size() != kTensorRank) {
    MS_LOG(ERROR) << "DepthToSpace runs on four-dimensional tensors.";
    return RET_ERROR;
  }
  const auto &in_shape = input->shape();
  const auto &out_shape = output->shape();
  const auto invalid = std::find_if(in_shape.begin(), in_shape.end(), [](int extent) { return extent <= 0; });
  if (invalid != in_shape.end()) {
    MS_LOG(ERROR) << "DepthToSpace input holds an extent that is not positive.";
    return RET_ERROR;
  }
  const auto block = static_cast<int64_t>(param_->block_size_);
  const auto block_square = block * block;
  const auto in_channels = static_cast<int64_t>(in_shape[kChannelDim]);
  if (in_channels % block_square != 0) {
    MS_LOG(ERROR) << "DepthToSpace spreads " << in_channels << " channels over blocks of " << block_square
                  << ", which does not divide them.";
    return RET_ERROR;
  }
  // The DSP works the output geometry out of the input shape alone, so the tensor it is handed has to be
  // the one it derives, or the move writes outside it.
  const int64_t out_height = BlockedOutSize(in_shape[kHeightDim], param_->block_size_);
  const int64_t out_width = BlockedOutSize(in_shape[kWidthDim], param_->block_size_);
  const int64_t out_channels = in_channels / block_square;
  const int64_t expected[kTensorRank] = {static_cast<int64_t>(in_shape[kBatchDim]), out_height, out_width,
                                         out_channels};
  for (size_t i = 0; i < kTensorRank; ++i) {
    if (expected[i] > std::numeric_limits<int>::max() || expected[i] != static_cast<int64_t>(out_shape[i])) {
      MS_LOG(ERROR) << "DepthToSpace output extent " << out_shape[i] << " at dimension " << i << " does not follow "
                    << "from an input of " << in_shape[i] << " by a block of " << param_->block_size_ << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int DepthToSpaceDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the tensors are looked at again before any pointer goes over.
  if (Prepare() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "DepthToSpace DSP allocator is null.";
    return RET_ERROR;
  }
  auto *input = Input();
  auto *output = Output();
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "DepthToSpace tensor data is null.";
    return RET_ERROR;
  }
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_device_ptr == 0 || out_device_ptr == 0) {
    MS_LOG(ERROR) << "DepthToSpace device ptr is null.";
    return RET_ERROR;
  }
  auto in_shape = input->shape();
  const auto dtype = input->data_type();
  const int ret =
    depth_to_space_func(in_device_ptr, out_device_ptr, in_shape.data(), param_->block_size_, param_->mode_,
                        static_cast<unsigned int>(core_mask_), static_cast<int>(dtype), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "DepthToSpace run failed, dtype=" << static_cast<int>(dtype) << ", ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and complex128. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_DepthToSpace, DSPKernelCreator<DepthToSpaceDSPKernel>)
#endif
}  // namespace mindspore::kernel
