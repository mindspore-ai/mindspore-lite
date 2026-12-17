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

#include "src/litert/kernel/dsp/kernel/slice_fusion.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SliceFusion;

namespace mindspore::kernel {
namespace {
constexpr size_t kTensorCount = 4;  // input, begin, size and output
// The axes are carried as int32 values.
constexpr TypeId kIndexDataType = kNumberTypeInt32;
constexpr size_t kIndexRank = 1;
constexpr size_t kMinRank = 1;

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

int SliceFusionDSPKernel::Prepare() { return CheckSpecs(); }

int SliceFusionDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SliceFusion kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3) {
    MS_LOG(ERROR) << "SliceFusion expects " << INPUT_TENSOR_SIZE_3 << " inputs (input, begin, size), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SliceFusion expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kSliceInputIdx], in_tensors_[kSliceBeginIdx],
                                                            in_tensors_[kSliceSizeIdx], out_tensors_[0]};
  const std::array<const char *, kTensorCount> names = {"input", "begin", "size", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "SliceFusion " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SliceFusion unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (tensors[3]->data_type() != data_type) {
    MS_LOG(ERROR) << "SliceFusion output dtype " << static_cast<int>(tensors[3]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (tensors[1]->data_type() != kIndexDataType || tensors[2]->data_type() != kIndexDataType) {
    MS_LOG(ERROR) << "SliceFusion begin and size must be the " << static_cast<int>(kIndexDataType) << " int32 values.";
    return RET_ERROR;
  }
  if (tensors[1]->shape().size() != kIndexRank || tensors[2]->shape().size() != kIndexRank) {
    MS_LOG(ERROR) << "SliceFusion begin and size are one vector each.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SliceFusionDSPKernel::ResolveWindow() {
  const auto in_shape = in_tensors_[kSliceInputIdx]->shape();
  rank_ = 0;
  if (in_shape.size() < kMinRank || in_shape.size() > kSliceMaxRank) {
    MS_LOG(ERROR) << "SliceFusion input has rank " << in_shape.size() << "; the device reads between " << kMinRank
                  << " and " << kSliceMaxRank << " axes.";
    return RET_ERROR;
  }
  const auto rank = in_shape.size();
  const auto *given_begin = reinterpret_cast<const int32_t *>(in_tensors_[kSliceBeginIdx]->data());
  const auto *given_size = reinterpret_cast<const int32_t *>(in_tensors_[kSliceSizeIdx]->data());
  if (in_tensors_[kSliceBeginIdx]->ElementsNum() != static_cast<int64_t>(rank) ||
      in_tensors_[kSliceSizeIdx]->ElementsNum() != static_cast<int64_t>(rank)) {
    MS_LOG(ERROR) << "SliceFusion begin holds " << in_tensors_[kSliceBeginIdx]->ElementsNum() << " and size holds "
                  << in_tensors_[kSliceSizeIdx]->ElementsNum() << " values against an input of rank " << rank << ".";
    return RET_ERROR;
  }
  if (given_begin == nullptr || given_size == nullptr) {
    // A graph whose begin or size is only known at run time has to be refused here rather than read as zero.
    MS_LOG(ERROR) << "SliceFusion begin or size data is null.";
    return RET_ERROR;
  }
  for (size_t i = 0; i < rank; ++i) {
    const auto extent = in_shape[i];
    const auto start = given_begin[i];
    if (start < 0 || start >= extent) {
      MS_LOG(ERROR) << "SliceFusion begins at " << start << " on an axis of extent " << extent << ".";
      return RET_ERROR;
    }
    // A negative size takes the rest of the axis, matching InitSliceStruct in the nnacl slice kernel.
    const auto length = given_size[i] < 0 ? extent - start : given_size[i];
    // Compared without adding the two operands, whose sum could overflow on a huge size from the model.
    if (length <= 0 || length > extent - start) {
      MS_LOG(ERROR) << "SliceFusion takes " << length << " values from " << start << " on an axis of extent " << extent
                    << ".";
      return RET_ERROR;
    }
    in_shape_[i] = extent;
    begin_[i] = start;
    size_[i] = length;
  }
  rank_ = rank;
  return RET_OK;
}

int SliceFusionDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  if (ResolveWindow() != RET_OK) {
    return RET_ERROR;
  }
  const auto out_shape = out_tensors_[0]->shape();
  if (out_shape.size() != rank_) {
    MS_LOG(ERROR) << "SliceFusion output has rank " << out_shape.size() << " against the input rank " << rank_ << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < rank_; ++i) {
    if (out_shape[i] != size_[i]) {
      MS_LOG(ERROR) << "SliceFusion output takes " << out_shape[i] << " values on axis " << i << " while size asks for "
                    << size_[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SliceFusionDSPKernel::Run() {
  // The window is resolved in CheckSpecs at prepare time. Only a kernel created while the output shape was still
  // unknown reaches Run without it, and that one resolves here once.
  if (rank_ == 0 && CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kSliceInputIdx];
  auto *output = out_tensors_[0];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SliceFusion DSP allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SliceFusion input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "SliceFusion device pointer is null.";
    return RET_ERROR;
  }
  // The shape, begin and size are read on the host by the library and copied into its parameter block, so they go over
  // from the cached blocks rather than as device addresses.
  const int ret = slice_func(input_ptr, output_ptr, in_shape_.data(), static_cast<int>(rank_), begin_.data(),
                             size_.data(), static_cast<unsigned int>(core_mask_), static_cast<int>(input->data_type()),
                             static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "SliceFusion run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SliceFusion, DSPKernelCreator<SliceFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
