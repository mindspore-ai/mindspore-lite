/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "src/litert/kernel/dsp/kernel/shape.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Shape;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The shape is written out as int32 values, which is the only width the device carries it in.
constexpr TypeId kShapeDataType = kNumberTypeInt32;
constexpr size_t kMinRank = 1;
constexpr size_t kMaxRank = 8;
}  // namespace

ShapeDSPKernel::~ShapeDSPKernel() {
  if (shape_buffer_ != nullptr && dsp_runtime_ != nullptr) {
    auto allocator = dsp_runtime_->GetAllocator();
    if (allocator != nullptr) {
      allocator->Free(shape_buffer_);
    }
    shape_buffer_ = nullptr;
  }
}

int ShapeDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Shape kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Shape expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Shape expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Shape " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  // The width of the operand itself does not matter: only its shape is written out.
  if (tensors[1]->data_type() != kShapeDataType) {
    MS_LOG(ERROR) << "Shape output dtype " << static_cast<int>(tensors[1]->data_type()) << " against the "
                  << static_cast<int>(kShapeDataType) << " the device writes it in.";
    return RET_ERROR;
  }
  const auto &in_shape = tensors[0]->shape();
  if (in_shape.size() < kMinRank || in_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "Shape input has rank " << in_shape.size() << "; the device carries between " << kMinRank
                  << " and " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  if (tensors[1]->ElementsNum() != static_cast<int64_t>(in_shape.size())) {
    MS_LOG(ERROR) << "Shape output holds " << tensors[1]->ElementsNum() << " values against the input rank "
                  << in_shape.size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ShapeDSPKernel::FillShapeBuffer() {
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  const auto bytes = in_shape.size() * sizeof(int32_t);
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Shape DSP allocator is null.";
    return RET_ERROR;
  }
  if (shape_buffer_ == nullptr || shape_bytes_ != bytes) {
    if (shape_buffer_ != nullptr) {
      allocator->Free(shape_buffer_);
      shape_buffer_ = nullptr;
    }
    shape_buffer_ = allocator->Malloc(bytes);
    if (shape_buffer_ == nullptr) {
      MS_LOG(ERROR) << "Shape failed to allocate " << bytes << " bytes for the shape.";
      return RET_ERROR;
    }
    shape_bytes_ = bytes;
  }
  // The device reads the shape from this buffer, so it is written through the host view of the device memory.
  auto *values = reinterpret_cast<int32_t *>(shape_buffer_);
  for (size_t i = 0; i < in_shape.size(); ++i) {
    values[i] = static_cast<int32_t>(in_shape[i]);
  }
  return RET_OK;
}

int ShapeDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  const auto bad_extent = std::find_if(in_shape.begin(), in_shape.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != in_shape.end()) {
    MS_LOG(ERROR) << "Shape input holds an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ShapeDSPKernel::Prepare() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  return FillShapeBuffer();
}

int ShapeDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (FillShapeBuffer() != RET_OK) {
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Shape DSP allocator is null.";
    return RET_ERROR;
  }
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "Shape output data is null.";
    return RET_ERROR;
  }
  const uint64_t shape_ptr = allocator->GetDeviceMemPtr(shape_buffer_);
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (shape_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "Shape device pointer for " << (shape_ptr == 0 ? "shape" : "output") << " is null.";
    return RET_ERROR;
  }
  // The size is the byte count the device copies, not the number of axes.
  const int ret =
    shape_func(shape_ptr, output_ptr, static_cast<int>(shape_bytes_), static_cast<unsigned int>(core_mask_),
               static_cast<int>(kShapeDataType), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Shape run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Shape, DSPKernelCreator<ShapeDSPKernel>)
}  // namespace mindspore::kernel
