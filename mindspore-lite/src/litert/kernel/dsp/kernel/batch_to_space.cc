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

#include "src/litert/kernel/dsp/kernel/batch_to_space.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include "src/litert/kernel/cpu/nnacl_c/batch_to_space_parameter.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BatchToSpace;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
// Shape inference marks a dimension it could not settle with -1; DSPKernelCreator hands such a kernel
// back before CheckSpecs runs, and Run validates the geometry before it launches anything.
constexpr int kUnknownDim = -1;

// Both device entry points only move whole elements, so the accepted dtypes are exactly the ones
// the armc operator library builds a batch_to_space kernel for.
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

int BatchToSpaceDSPKernelBase::ResolveParameter() {
  // block_shape_ and crops_ are read by these two counts, so they have to stay the sizes the shared
  // parameter carries: a larger count would read past op_parameter_, a smaller one would leave zeros
  // in the shape check.
  static_assert(kBlockRank == static_cast<size_t>(BATCH_TO_SPACE_BLOCK_SHAPE_SIZE),
                "block_shape_ of BatchToSpaceParameter holds BATCH_TO_SPACE_BLOCK_SHAPE_SIZE values.");
  static_assert(kCropCount == static_cast<size_t>(COMM_SHAPE_SIZE),
                "crops_ of BatchToSpaceParameter holds COMM_SHAPE_SIZE values.");
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BatchToSpace parameter is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const BatchToSpaceParameter *>(op_parameter_);
  for (size_t dim = 0; dim < kBlockRank; ++dim) {
    if (param->block_shape_[dim] <= 0) {
      MS_LOG(ERROR) << "BatchToSpace block factor " << param->block_shape_[dim] << " of spatial dimension " << dim
                    << " must be positive.";
      return RET_ERROR;
    }
    block_shape_[dim] = param->block_shape_[dim];
  }
  for (size_t dim = 0; dim < kCropCount; ++dim) {
    if (param->crops_[dim] < 0) {
      MS_LOG(ERROR) << "BatchToSpace crop " << param->crops_[dim] << " must not be negative.";
      return RET_ERROR;
    }
    crops_[dim] = param->crops_[dim];
  }
  return RET_OK;
}

int BatchToSpaceDSPKernelBase::CheckShapes() const {
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  const auto &in_shape = input->shape();
  const auto &out_shape = output->shape();
  if (in_shape.size() != kRank || out_shape.size() != kRank) {
    MS_LOG(ERROR) << "BatchToSpace needs a 4D input and output, got ranks " << in_shape.size() << " and "
                  << out_shape.size() << "; only the NHWC layout is implemented on the DSP.";
    return RET_ERROR;
  }
  if (input->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "BatchToSpace output dtype " << static_cast<int>(output->data_type())
                  << " differs from the input dtype " << static_cast<int>(input->data_type()) << ".";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type())) {
    MS_LOG(ERROR) << "BatchToSpace does not support dtype " << static_cast<int>(input->data_type()) << ".";
    return RET_ERROR;
  }
  const int64_t block_height = block_shape_[kBlockHeight];
  const int64_t block_width = block_shape_[kBlockWidth];
  const int64_t block_area = block_height * block_width;
  const int64_t in_batch = in_shape[kBatchDim];
  if (in_batch < block_area || in_batch % block_area != 0) {
    MS_LOG(ERROR) << "BatchToSpace input batch " << in_batch << " is not a multiple of the block area " << block_area
                  << ", so the output batch would not be a whole number.";
    return RET_ERROR;
  }
  // batch_to_space_base.c folds the leading crops into the first output row and the trailing crops
  // into the last one, so the block factors and the crops together fix the whole output shape.
  const std::array<int64_t, kRank> expected = {
    in_batch / block_area, in_shape[kHeightDim] * block_height - crops_[kCropTop] - crops_[kCropBottom],
    in_shape[kWidthDim] * block_width - crops_[kCropLeft] - crops_[kCropRight], in_shape[kChannelDim]};
  const auto non_positive = std::find_if(expected.begin(), expected.end(), [](int64_t dim) { return dim <= 0; });
  if (non_positive != expected.end()) {
    MS_LOG(ERROR) << "BatchToSpace block factors " << block_height << "x" << block_width << " and crops ["
                  << crops_[kCropTop] << ", " << crops_[kCropBottom] << ", " << crops_[kCropLeft] << ", "
                  << crops_[kCropRight] << "] over a " << in_batch << "x" << in_shape[kHeightDim] << "x"
                  << in_shape[kWidthDim] << "x" << in_shape[kChannelDim] << " input leave an empty dimension.";
    return RET_ERROR;
  }
  const auto mismatch =
    std::mismatch(out_shape.begin(), out_shape.end(), expected.begin(), expected.end(),
                  [](int64_t actual_dim, int64_t expected_dim) { return actual_dim == expected_dim; });
  if (mismatch.first != out_shape.end()) {
    const auto dim = static_cast<size_t>(std::distance(out_shape.begin(), mismatch.first));
    MS_LOG(ERROR) << "BatchToSpace output dimension " << dim << " is " << *mismatch.first << " but the block factors "
                  << block_height << "x" << block_width << " and crops [" << crops_[kCropTop] << ", "
                  << crops_[kCropBottom] << ", " << crops_[kCropLeft] << ", " << crops_[kCropRight] << "] over a "
                  << in_batch << "x" << in_shape[kHeightDim] << "x" << in_shape[kWidthDim] << "x"
                  << in_shape[kChannelDim] << " input give " << *mismatch.second << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchToSpaceDSPKernelBase::ResolveGeometry() {
  const auto ret = ResolveParameter();
  if (ret != RET_OK) {
    return ret;
  }
  return CheckShapes();
}

int BatchToSpaceDSPKernelBase::CheckTensors() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "BatchToSpace expects 1 input, the value tensor, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "BatchToSpace expects 1 output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx] == nullptr || out_tensors_[kOutIdx] == nullptr) {
    MS_LOG(ERROR) << "BatchToSpace input or output tensor is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchToSpaceDSPKernelBase::CheckSpecs() {
  const auto ret = CheckTensors();
  if (ret != RET_OK) {
    return ret;
  }
  return ResolveGeometry();
}

int BatchToSpaceDSPKernelBase::Prepare() {
  const auto ret = CheckTensors();
  if (ret != RET_OK) {
    return ret;
  }
  // A kernel whose output shape is not inferred yet reaches Prepare without CheckSpecs having run,
  // and a resized graph re-runs Prepare alone: an unsettled dimension is not an error here because
  // Run settles the geometry again before any device pointer is taken.
  const auto &out_shape = out_tensors_[kOutIdx]->shape();
  if (std::find(out_shape.begin(), out_shape.end(), kUnknownDim) != out_shape.end()) {
    MS_LOG(DEBUG) << "BatchToSpace output shape is not inferred yet, leaving the geometry to Run.";
    return RET_OK;
  }
  return ResolveGeometry();
}

int BatchToSpaceDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BatchToSpace DSP allocator is null.";
    return RET_ERROR;
  }
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  // DSPKernelCreator skips CheckSpecs while the output shape is still unknown and ReSize only
  // re-runs Prepare, so the geometry the device will walk is validated once more here.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(input->data());
  if (in_device_ptr == 0) {
    MS_LOG(ERROR) << "BatchToSpace input device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_device_ptr == 0) {
    MS_LOG(ERROR) << "BatchToSpace output device ptr is null.";
    return RET_ERROR;
  }
  const auto &shape = input->shape();
  const auto ret = batch_to_space_func(
    in_device_ptr, out_device_ptr, static_cast<int>(shape[kBatchDim]), static_cast<int>(shape[kHeightDim]),
    static_cast<int>(shape[kWidthDim]), static_cast<int>(shape[kChannelDim]), block_shape_[kBlockHeight],
    block_shape_[kBlockWidth], crops_[kCropTop], crops_[kCropBottom], crops_[kCropLeft], crops_[kCropRight],
    static_cast<unsigned int>(core_mask_), static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BatchToSpace run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_BatchToSpace, DSPKernelCreator<BatchToSpaceDSPKernel>)
#endif
}  // namespace mindspore::kernel
