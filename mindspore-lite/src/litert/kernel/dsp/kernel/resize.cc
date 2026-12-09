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

#include "src/litert/kernel/dsp/kernel/resize.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>

#include "armc/include/operator.h"
#include "nnacl_c/resize_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Resize;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// The device measures a resize along the four NHWC axes, height and width included.
constexpr size_t kRank = 4;
constexpr size_t kBatchAxis = 0;
constexpr size_t kHeightAxis = 1;
constexpr size_t kWidthAxis = 2;
constexpr size_t kChannelAxis = 3;
// The armc wrapper prepares weights for the bilinear and bicubic kernels only; the nearest branch has no prepared
// line buffers, so a nearest graph stays on the CPU until that path is verified.
// armc numbers the methods the way its own header does: bilinear 0, nearest 1, cubic 2 (csrc/resize.c:15-18). Lite's
// schema numbers LINEAR 0 as well, but the mapping below is written out rather than assumed: the resize_grad device
// family numbers them the other way round (bilinear 1, nearest 0), so "the same number" is not a rule this backend
// keeps.
constexpr int kDspMethodBilinear = 0;
// The three coordinate modes armc computes coordinates for, numbered 0/1/2 (csrc/resize.c:20-22).
constexpr int kDspModeAsymmetric = 0;
constexpr int kDspModeAlignCorners = 1;
constexpr int kDspModeHalfPixel = 2;

bool IsSupportedResizeDtype(TypeId dtype) {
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

bool HasPositiveAxes(const std::vector<int> &shape) {
  return shape.size() == kRank && shape[kBatchAxis] > 0 && shape[kHeightAxis] > 0 && shape[kWidthAxis] > 0 &&
         shape[kChannelAxis] > 0;
}
}  // namespace

int ResizeDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Resize kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Resize expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Resize expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, 2> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Resize input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedResizeDtype(data_type)) {
    MS_LOG(ERROR) << "Resize unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Resize output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the interpolation runs in the width it read.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ResizeDSPKernel::CheckGeometry() const {
  // The device walks the four NHWC axes, height and width included, so a tensor described in another layout would have
  // its channel read as a row and interpolated along the wrong axis.
  if (in_tensors_[kInputIdx]->format() != mindspore::NHWC || out_tensors_[kOutputIdx]->format() != mindspore::NHWC) {
    MS_LOG(ERROR) << "Resize walks the four NHWC axes; both tensors must be NHWC, got formats "
                  << static_cast<int>(in_tensors_[kInputIdx]->format()) << " and "
                  << static_cast<int>(out_tensors_[kOutputIdx]->format()) << ".";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (!HasPositiveAxes(in_shape) || !HasPositiveAxes(out_shape)) {
    MS_LOG(ERROR) << "Resize needs positive NHWC shapes on both sides, got ranks " << in_shape.size() << " and "
                  << out_shape.size() << ".";
    return RET_ERROR;
  }
  // The batch and the channel are not resized: the device walks them as the stride of a row.
  if (in_shape[kBatchAxis] != out_shape[kBatchAxis] || in_shape[kChannelAxis] != out_shape[kChannelAxis]) {
    MS_LOG(ERROR) << "Resize keeps batch and channels; input is " << in_shape[kBatchAxis] << " by "
                  << in_shape[kChannelAxis] << " and output " << out_shape[kBatchAxis] << " by "
                  << out_shape[kChannelAxis] << ".";
    return RET_ERROR;
  }
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "Resize invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ResizeDSPKernel::MapMethod(int method) const {
  switch (method) {
    case schema::ResizeMethod_LINEAR:
      return kDspMethodBilinear;
    default:
      return -1;
  }
}

int ResizeDSPKernel::MapCoordinateMode(int mode) const {
  switch (mode) {
    case schema::CoordinateTransformMode_ASYMMETRIC:
      return kDspModeAsymmetric;
    case schema::CoordinateTransformMode_ALIGN_CORNERS:
      return kDspModeAlignCorners;
    case schema::CoordinateTransformMode_HALF_PIXEL:
      return kDspModeHalfPixel;
    default:
      return -1;
  }
}

int ResizeDSPKernel::CheckAttributes() const {
  const auto *param = reinterpret_cast<const ResizeParameter *>(op_parameter_);
  if (MapMethod(param->method_) < 0) {
    MS_LOG(ERROR)
      << "Resize method " << param->method_
      << " has no prepared device path; only the linear method (schema ResizeMethod_LINEAR) is served here.";
    return RET_ERROR;
  }
  if (MapCoordinateMode(param->coordinate_transform_mode_) < 0) {
    MS_LOG(ERROR) << "Resize coordinate transform mode " << param->coordinate_transform_mode_
                  << " is not one the device supports (asymmetric, align-corners and half-pixel are).";
    return RET_ERROR;
  }
  if (param->preserve_aspect_ratio_) {
    MS_LOG(ERROR) << "Resize with preserve_aspect_ratio is not supported on the device.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ResizeDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckAttributes() != RET_OK) {
    return RET_ERROR;
  }
  return CheckGeometry();
}

int ResizeDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and ReSize may run without a fresh
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ResizeDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ResizeDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "ResizeDSPKernel device pointer for the " << (input_ptr == 0 ? "input" : "output") << " is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const ResizeParameter *>(op_parameter_);
  const auto &in_shape = input->shape();
  const auto &out_shape = output->shape();
  std::array<int, kRank> described_in{};
  std::array<int, kRank> described_out{};
  std::copy_n(in_shape.begin(), kRank, described_in.begin());
  std::copy_n(out_shape.begin(), kRank, described_out.begin());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int method = MapMethod(param->method_);
  const int mode = MapCoordinateMode(param->coordinate_transform_mode_);
  if (method < 0 || mode < 0) {
    MS_LOG(ERROR) << "Resize method " << param->method_ << " or coordinate mode " << param->coordinate_transform_mode_
                  << " has no device mapping; CheckSpecs should have refused it.";
    return RET_ERROR;
  }
  const auto ret = resize_func(input_ptr, output_ptr, described_in.data(), described_out.data(), method, mode,
                               param->cubic_coeff_, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ResizeDSPKernel run failed, ret=" << ret << ", method=" << param->method_ << ", dtype=" << dtype
                  << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Resize, DSPKernelCreator<ResizeDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16, and only for the linear method -- the shipped fp16 bicubic kernel is known to be wrong, which is
// another reason the method above is held to linear.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Resize, DSPKernelCreator<ResizeDSPKernel>)
#endif
}  // namespace mindspore::kernel
