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

#include "src/litert/kernel/dsp/kernel/space_to_depth.h"

#include <array>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/space_to_depth_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SpaceToDepth;

namespace mindspore::kernel {
namespace {
constexpr size_t kRank = 4;  // the device reads NHWC as four axes
constexpr size_t kDimN = 0;
constexpr size_t kDimH = 1;
constexpr size_t kDimW = 2;
constexpr size_t kDimC = 3;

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

int SpaceToDepthDSPKernel::Prepare() { return CheckSpecs(); }

int SpaceToDepthDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SpaceToDepth kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SpaceToDepth expects " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SpaceToDepth expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *input = in_tensors_[0];
  const lite::Tensor *output = out_tensors_[0];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "SpaceToDepth input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SpaceToDepth unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != data_type) {
    MS_LOG(ERROR) << "SpaceToDepth output dtype " << static_cast<int>(output->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The block size comes from the parameter and the device divides the spatial extents by it.
  const auto *param = reinterpret_cast<const SpaceToDepthParameter *>(op_parameter_);
  if (param->block_size_ <= 0) {
    MS_LOG(ERROR) << "SpaceToDepth block size must be positive, got " << param->block_size_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SpaceToDepthDSPKernel::ResolveGeometry() {
  const auto &in_shape = in_tensors_[0]->shape();
  if (in_shape.size() != kRank) {
    MS_LOG(ERROR) << "SpaceToDepth input has rank " << in_shape.size() << "; the device reads NHWC as " << kRank
                  << " axes.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SpaceToDepthParameter *>(op_parameter_);
  const auto block_size = param->block_size_;
  const int64_t batch = in_shape[kDimN];
  const int64_t height = in_shape[kDimH];
  const int64_t width = in_shape[kDimW];
  const int64_t channel = in_shape[kDimC];
  if (batch <= 0 || height <= 0 || width <= 0 || channel <= 0) {
    MS_LOG(ERROR) << "SpaceToDepth input holds a non-positive extent.";
    return RET_ERROR;
  }
  // The device reads the extents as int32 values, so a shape that does not fit them is refused.
  const auto max_extent = std::numeric_limits<int32_t>::max();
  if (batch > max_extent || height > max_extent || width > max_extent || channel > max_extent) {
    MS_LOG(ERROR) << "SpaceToDepth input extent {" << batch << ", " << height << ", " << width << ", " << channel
                  << "} does not fit the int32 shape the device reads.";
    return RET_ERROR;
  }
  if (height % block_size != 0 || width % block_size != 0) {
    MS_LOG(ERROR) << "SpaceToDepth spatial extents " << height << " and " << width
                  << " are not divisible by the block size " << block_size << ".";
    return RET_ERROR;
  }
  const int64_t out_h = height / block_size;
  const int64_t out_w = width / block_size;
  const int64_t out_c = channel * block_size * block_size;

  const auto &out_shape = out_tensors_[0]->shape();
  if (out_shape.size() != kRank || out_shape[kDimN] != batch || out_shape[kDimH] != out_h ||
      out_shape[kDimW] != out_w || out_shape[kDimC] != out_c) {
    MS_LOG(ERROR) << "SpaceToDepth output is not the depth shape {" << batch << ", " << out_h << ", " << out_w << ", "
                  << out_c << "}.";
    return RET_ERROR;
  }

  in_shape_ = {static_cast<int32_t>(batch), static_cast<int32_t>(height), static_cast<int32_t>(width),
               static_cast<int32_t>(channel)};
  return RET_OK;
}

int SpaceToDepthDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveGeometry();
}

int SpaceToDepthDSPKernel::Run() {
  // Resolved again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[0];
  auto *output = out_tensors_[0];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SpaceToDepth DSP allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SpaceToDepth input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "SpaceToDepth device pointer is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SpaceToDepthParameter *>(op_parameter_);
  const int ret = space_to_depth_func(input_ptr, output_ptr, in_shape_.data(), param->block_size_,
                                      static_cast<unsigned int>(core_mask_), static_cast<int>(input->data_type()),
                                      static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SpaceToDepth, DSPKernelCreator<SpaceToDepthDSPKernel>)
#endif
}  // namespace mindspore::kernel
