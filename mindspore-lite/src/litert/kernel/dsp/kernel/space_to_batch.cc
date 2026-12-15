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

#include "src/litert/kernel/dsp/kernel/space_to_batch.h"

#include <array>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32/space_to_batch_fp32.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SpaceToBatch;
using mindspore::schema::PrimitiveType_SpaceToBatchND;

namespace mindspore::kernel {
namespace {
constexpr size_t kMinInputCount = 1;  // the block and paddings may live in the parameter
constexpr size_t kMaxInputCount = 3;
constexpr size_t kRank = 4;  // the device reads NHWC as four axes
constexpr size_t kDimN = 0;
constexpr size_t kDimH = 1;
constexpr size_t kDimW = 2;
constexpr size_t kDimC = 3;
constexpr size_t kPadTop = 0;
constexpr size_t kPadBottom = 1;
constexpr size_t kPadLeft = 2;
constexpr size_t kPadRight = 3;
// The device blocks the H and W axes, so every description is two blocks and four bounds wide.
constexpr size_t kBlockCount = 2;
constexpr size_t kPaddingCount = 4;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
// The axes are carried as int32 values when the block and paddings come as operands.
constexpr TypeId kIndexDataType = kNumberTypeInt32;
constexpr size_t kIndexRank = 1;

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

int SpaceToBatchDSPKernel::Prepare() { return CheckSpecs(); }

int SpaceToBatchDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SpaceToBatch kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < kMinInputCount || in_tensors_.size() > kMaxInputCount) {
    MS_LOG(ERROR) << "SpaceToBatch expects " << kMinInputCount << " or " << kMaxInputCount
                  << " inputs (input[, block, paddings]), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SpaceToBatch expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const lite::Tensor *input = in_tensors_[kStbInputIdx];
  const lite::Tensor *output = out_tensors_[0];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "SpaceToBatch input or output is null.";
    return RET_ERROR;
  }
  // The block and paddings may live in the parameter instead of the graph, so they are only
  // required when the graph carries them as operands.
  const lite::Tensor *block = in_tensors_.size() == kMaxInputCount ? in_tensors_[kStbBlockIdx] : nullptr;
  const lite::Tensor *padding = in_tensors_.size() == kMaxInputCount ? in_tensors_[kStbPadIdx] : nullptr;
  if (in_tensors_.size() == kMaxInputCount && (block == nullptr || padding == nullptr)) {
    MS_LOG(ERROR) << "SpaceToBatch block or paddings is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SpaceToBatch unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != data_type) {
    MS_LOG(ERROR) << "SpaceToBatch output dtype " << static_cast<int>(output->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (in_tensors_.size() == kMaxInputCount) {
    if (block->data_type() != kIndexDataType || padding->data_type() != kIndexDataType) {
      MS_LOG(ERROR) << "SpaceToBatch block and paddings must be the " << static_cast<int>(kIndexDataType)
                    << " int32 values.";
      return RET_ERROR;
    }
    if (block->shape().size() != kIndexRank || padding->shape().size() != kIndexRank) {
      MS_LOG(ERROR) << "SpaceToBatch block and paddings are one vector each.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SpaceToBatchDSPKernel::ReadDescription(std::array<int32_t, 2> *block, std::array<int32_t, 4> *padding) const {
  const auto *param = reinterpret_cast<const SpaceToBatchParameter *>(op_parameter_);
  const auto *block_data = param->block_sizes_;
  const auto *padding_data = param->paddings_;
  int64_t block_count = param->m_;
  int64_t pad_count = static_cast<int64_t>(kPaddingCount);
  if (in_tensors_.size() == kMaxInputCount) {
    // The operands carry the description at run time; either way the device blocks H and W only.
    block_data = reinterpret_cast<const int32_t *>(in_tensors_[kStbBlockIdx]->data());
    padding_data = reinterpret_cast<const int32_t *>(in_tensors_[kStbPadIdx]->data());
    if (block_data == nullptr || padding_data == nullptr) {
      // A graph whose block or paddings is only known later has to be refused here rather than read as zero.
      MS_LOG(ERROR) << "SpaceToBatch block or paddings data is null.";
      return RET_ERROR;
    }
    block_count = in_tensors_[kStbBlockIdx]->ElementsNum();
    pad_count = in_tensors_[kStbPadIdx]->ElementsNum();
  }
  // The read below is two blocks and four bounds wide, so a narrower description would be read past its end.
  if (block_count != static_cast<int64_t>(kBlockCount) || pad_count != static_cast<int64_t>(kPaddingCount)) {
    MS_LOG(ERROR) << "SpaceToBatch block holds " << block_count << " and paddings hold " << pad_count
                  << " values; the device blocks the H and W axes with a pair of bounds each.";
    return RET_ERROR;
  }
  *block = {block_data[0], block_data[1]};
  *padding = {padding_data[kPadTop], padding_data[kPadBottom], padding_data[kPadLeft], padding_data[kPadRight]};
  return RET_OK;
}

int SpaceToBatchDSPKernel::ResolveGeometry() {
  const auto &in_shape = in_tensors_[kStbInputIdx]->shape();
  if (in_shape.size() != kRank) {
    MS_LOG(ERROR) << "SpaceToBatch input has rank " << in_shape.size() << "; the device reads NHWC as " << kRank
                  << " axes.";
    return RET_ERROR;
  }
  std::array<int32_t, 2> block = {};
  std::array<int32_t, 4> padding = {};
  if (ReadDescription(&block, &padding) != RET_OK) {
    return RET_ERROR;
  }
  const auto batch = in_shape[kDimN];
  const auto height = in_shape[kDimH];
  const auto width = in_shape[kDimW];
  const auto channel = in_shape[kDimC];
  if (batch <= 0 || height <= 0 || width <= 0 || channel <= 0) {
    MS_LOG(ERROR) << "SpaceToBatch input holds a non-positive extent.";
    return RET_ERROR;
  }
  if (block[0] <= 0 || block[1] <= 0) {
    MS_LOG(ERROR) << "SpaceToBatch block sizes must be positive, got " << block[0] << " and " << block[1] << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < padding.size(); ++i) {
    if (padding[i] < 0) {
      MS_LOG(ERROR) << "SpaceToBatch paddings must not be negative, got " << padding[i] << " on bound " << i << ".";
      return RET_ERROR;
    }
  }
  const auto padded_h = static_cast<int64_t>(height) + padding[kPadTop] + padding[kPadBottom];
  const auto padded_w = static_cast<int64_t>(width) + padding[kPadLeft] + padding[kPadRight];
  if (padded_h % block[0] != 0 || padded_w % block[1] != 0) {
    MS_LOG(ERROR) << "SpaceToBatch padded extents " << padded_h << " and " << padded_w
                  << " are not divisible by the block " << block[0] << " and " << block[1] << ".";
    return RET_ERROR;
  }
  const int64_t out_batch = static_cast<int64_t>(batch) * block[0] * block[1];
  const int64_t out_h = padded_h / block[0];
  const int64_t out_w = padded_w / block[1];
  if (out_batch > kMaxElements / (out_h * out_w * channel)) {
    MS_LOG(ERROR) << "SpaceToBatch output would exceed the element count the device counts in.";
    return RET_ERROR;
  }

  const auto &out_shape = out_tensors_[0]->shape();
  if (out_shape.size() != kRank || out_shape[kDimN] != out_batch || out_shape[kDimH] != out_h ||
      out_shape[kDimW] != out_w || out_shape[kDimC] != channel) {
    MS_LOG(ERROR) << "SpaceToBatch output is not the batched shape {" << out_batch << ", " << out_h << ", " << out_w
                  << ", " << channel << "}.";
    return RET_ERROR;
  }

  in_shape_ = {batch, height, width, channel};
  block_ = block;
  paddings_ = padding;
  return RET_OK;
}

int SpaceToBatchDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveGeometry();
}

int SpaceToBatchDSPKernel::Run() {
  // Resolved again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kStbInputIdx];
  auto *output = out_tensors_[0];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SpaceToBatch DSP allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SpaceToBatch input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "SpaceToBatch device pointer is null.";
    return RET_ERROR;
  }
  int ret = 0;
  if (op_parameter_->type_ == schema::PrimitiveType_SpaceToBatch) {
    ret = space_to_batch_func(input_ptr, output_ptr, in_shape_[kDimN], in_shape_[kDimH], in_shape_[kDimW],
                              in_shape_[kDimC], block_[0], block_[1], paddings_[kPadTop], paddings_[kPadBottom],
                              paddings_[kPadLeft], paddings_[kPadRight], static_cast<unsigned int>(core_mask_),
                              static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  } else {
    ret = space_to_batch_nd_func(input_ptr, output_ptr, in_shape_.data(), block_.data(), paddings_.data(),
                                 static_cast<unsigned int>(core_mask_), static_cast<int>(input->data_type()),
                                 static_cast<int>(GetMemType()));
  }
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SpaceToBatch, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SpaceToBatchND, DSPKernelCreator<SpaceToBatchDSPKernel>)
#endif
}  // namespace mindspore::kernel
