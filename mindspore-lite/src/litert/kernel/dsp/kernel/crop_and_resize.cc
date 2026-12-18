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

#include "src/litert/kernel/dsp/kernel/crop_and_resize.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "nnacl_c/resize_parameter.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_CropAndResize;

namespace mindspore::kernel {

namespace {
constexpr size_t kImageIdx = 0;
constexpr size_t kBoxesIdx = 1;
constexpr size_t kBoxIndexIdx = 2;
constexpr size_t kCropSizeIdx = 3;
constexpr size_t kOutIdx = 0;
constexpr size_t kNhwcRank = 4;
constexpr int kMethodLinear = 0;
constexpr size_t kBoxCoords = 4;
constexpr size_t kCropSizeElems = 2;
constexpr size_t kDimC = 3;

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

bool IsValidShape(const std::vector<int> &shape) {
  if (shape.size() != kNhwcRank) {
    return false;
  }
  return std::all_of(shape.begin(), shape.end(), [](int d) { return d > 0; });
}
}  // namespace

int CropAndResizeDSPKernel::CheckTensors() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_4 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "CropAndResize expects 4 inputs and 1 output.";
    return RET_ERROR;
  }
  const auto *image = in_tensors_[kImageIdx];
  const auto *boxes = in_tensors_[kBoxesIdx];
  const auto *box_index = in_tensors_[kBoxIndexIdx];
  const auto *crop_size = in_tensors_[kCropSizeIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (image == nullptr || boxes == nullptr || box_index == nullptr || crop_size == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "CropAndResize input/output tensor is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int CropAndResizeDSPKernel::CheckTensorContracts() {
  const auto *image = in_tensors_[kImageIdx];
  const auto *boxes = in_tensors_[kBoxesIdx];
  const auto *box_index = in_tensors_[kBoxIndexIdx];
  const auto *crop_size = in_tensors_[kCropSizeIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (!IsSupportedDtype(image->data_type()) || output->data_type() != image->data_type()) {
    MS_LOG(ERROR) << "CropAndResize unsupported or mismatched image/output dtype.";
    return RET_ERROR;
  }
  if (boxes->data_type() != kNumberTypeFloat32 || box_index->data_type() != kNumberTypeInt32 ||
      crop_size->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "CropAndResize expects fp32 boxes and int32 box_index/crop_size.";
    return RET_ERROR;
  }
  if (!IsValidShape(image->shape()) || !IsValidShape(output->shape()) ||
      image->shape()[kDimC] != output->shape()[kDimC]) {
    MS_LOG(ERROR) << "CropAndResize image/output shape or channel mismatch.";
    return RET_ERROR;
  }
  if (box_index->ElementsNum() <= 0 || box_index->ElementsNum() != static_cast<int64_t>(output->shape()[0])) {
    MS_LOG(ERROR) << "CropAndResize box_index count must match the output batch.";
    return RET_ERROR;
  }
  if (boxes->ElementsNum() % static_cast<int64_t>(kBoxCoords) != 0 ||
      box_index->ElementsNum() * static_cast<int64_t>(kBoxCoords) != boxes->ElementsNum()) {
    MS_LOG(ERROR) << "CropAndResize boxes/box_index element num mismatch.";
    return RET_ERROR;
  }
  if (crop_size->ElementsNum() != static_cast<int64_t>(kCropSizeElems)) {
    MS_LOG(ERROR) << "CropAndResize crop_size must hold 2 elements.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const CropAndResizeParameter *>(op_parameter_);
  if (param == nullptr || param->method_ != kMethodLinear) {
    MS_LOG(ERROR) << "CropAndResize DSP only supports bilinear method.";
    return RET_ERROR;
  }
  return RET_OK;
}

int CropAndResizeDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK || CheckTensorContracts() != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int CropAndResizeDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_4 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "CropAndResizeDSPKernel input/output tensor count invalid.";
    return RET_ERROR;
  }
  for (size_t i = 0; i < INPUT_TENSOR_SIZE_4; ++i) {
    if (in_tensors_[i] == nullptr || in_tensors_[i]->data() == nullptr) {
      MS_LOG(ERROR) << "CropAndResizeDSPKernel input " << i << " invalid.";
      return RET_ERROR;
    }
  }
  if (out_tensors_[kOutIdx] == nullptr || out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "CropAndResizeDSPKernel output data is null.";
    return RET_ERROR;
  }
  // CheckSpecs may be skipped for dynamic shape; the SDK wrapper reads exactly 4 ints from each shape
  // and uses them for DMA sizing, so a negative or missing dimension must be rejected here.
  const auto *image = in_tensors_[kImageIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (!IsValidShape(image->shape()) || !IsValidShape(output->shape())) {
    MS_LOG(ERROR) << "CropAndResizeDSPKernel image/output shape is not 4D with positive dims.";
    return RET_ERROR;
  }
  const auto &image_shape = image->shape();
  const auto &output_shape = output->shape();
  const auto *box_index = in_tensors_[kBoxIndexIdx];
  const auto *crop_size = in_tensors_[kCropSizeIdx];
  const auto *crop_size_data = reinterpret_cast<const int32_t *>(crop_size->data());
  if (crop_size_data[0] != output_shape[1] || crop_size_data[1] != output_shape[2]) {
    MS_LOG(ERROR) << "CropAndResize crop_size [" << crop_size_data[0] << ", " << crop_size_data[1]
                  << "] does not match output spatial shape [" << output_shape[1] << ", " << output_shape[2] << "].";
    return RET_ERROR;
  }
  // UpdateWeights can replace constant indices in place, and a resize can change the valid batch range.
  const auto *box_index_data = reinterpret_cast<const int32_t *>(box_index->data());
  const int64_t box_count = box_index->ElementsNum();
  for (int64_t i = 0; i < box_count; ++i) {
    if (box_index_data[i] < 0 || box_index_data[i] >= image_shape[0]) {
      MS_LOG(ERROR) << "CropAndResize box_index[" << i << "]=" << box_index_data[i] << " out of range [0, "
                    << image_shape[0] << ").";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int CropAndResizeDSPKernel::Prepare() { return RET_OK; }

int CropAndResizeDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "CropAndResizeDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const auto *image = in_tensors_[kImageIdx];
  const auto *boxes = in_tensors_[kBoxesIdx];
  const auto *box_index = in_tensors_[kBoxIndexIdx];
  const auto *output = out_tensors_[kOutIdx];
  const uint64_t image_ptr = allocator->GetDeviceMemPtr(image->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  const uint64_t boxes_ptr = allocator->GetDeviceMemPtr(boxes->data());
  const uint64_t box_index_ptr = allocator->GetDeviceMemPtr(box_index->data());
  if (image_ptr == 0 || out_ptr == 0 || boxes_ptr == 0 || box_index_ptr == 0) {
    MS_LOG(ERROR) << "CropAndResizeDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  std::vector<int> input_shape = image->shape();
  std::vector<int> output_shape = output->shape();
  const auto *param = reinterpret_cast<const CropAndResizeParameter *>(op_parameter_);
  if (param == nullptr) {
    MS_LOG(ERROR) << "CropAndResizeDSPKernel param is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(image->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = crop_and_resize_func(image_ptr, out_ptr, box_index_ptr, boxes_ptr, input_shape.data(), output_shape.data(),
                                 param->extrapolation_value_, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_CropAndResize, DSPKernelCreator<CropAndResizeDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_CropAndResize, DSPKernelCreator<CropAndResizeDSPKernel>)
#endif
}  // namespace mindspore::kernel
