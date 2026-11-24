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

#include "src/litert/kernel/dsp/kernel/resize_grad.h"
#include <cstring>
#include "src/litert/kernel_registry.h"
#include "src/common/utils.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ResizeGrad;

namespace mindspore::kernel {

constexpr int kInIdx = 0;
constexpr int kOutIdx = 0;
constexpr int kDspModeNearest = 0;
constexpr int kDspModeBilinear = 1;
constexpr int kResizeGradFormatNhwc = 0;
constexpr int kResizeGradFormatNchw = 1;

static bool IsSupportedDtype(TypeId dtype) {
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

// DSP lib uses a different method numbering and an inverted format numbering vs Lite schema.
static int MapMethod(int method, int *mode) {
  if (method == static_cast<int>(schema::ResizeMethod_NEAREST)) {
    *mode = kDspModeNearest;
    return RET_OK;
  }
  if (method == static_cast<int>(schema::ResizeMethod_LINEAR)) {
    *mode = kDspModeBilinear;
    return RET_OK;
  }
  return RET_ERROR;
}

static int MapFormat(int format) { return format == mindspore::NHWC ? kResizeGradFormatNhwc : kResizeGradFormatNchw; }

// Same as CPU ResizeGradCPUKernel::Scaling.
static float Scaling(int in_size, int out_size, bool align_corners) {
  return (align_corners && out_size > 1) ? static_cast<float>(in_size - 1) / static_cast<float>(out_size - 1)
                                         : static_cast<float>(in_size) / static_cast<float>(out_size);
}

int ResizeGradDSPKernel::CheckSpecs() {
  // ResizeGrad takes (gradient, target_shape); output shape is inferred from in[1].
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "resize_grad expects two inputs and one output.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "resize_grad param is null.";
    return RET_ERROR;
  }
  int mode = 0;
  if (MapMethod(param_->method, &mode) != RET_OK) {
    MS_LOG(ERROR) << "resize_grad unsupported method: " << param_->method;
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || in_tensors_[1] == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "resize_grad input/shape/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(input->data_type()) || input->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "resize_grad unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ResizeGradDSPKernel::CheckRunPreconditions() {
  if (param_ == nullptr || in_tensors_.size() != INPUT_TENSOR_SIZE_2 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1 ||
      in_tensors_[kInIdx] == nullptr || in_tensors_[1] == nullptr || out_tensors_[kOutIdx] == nullptr) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel param/tensor invalid.";
    return RET_ERROR;
  }
  int mode = 0;
  if (MapMethod(param_->method, &mode) != RET_OK) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel unsupported method.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(out_tensors_[kOutIdx]->data_type()) ||
      in_tensors_[kInIdx]->data_type() != out_tensors_[kOutIdx]->data_type()) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx]->data() == nullptr || out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ResizeGradDSPKernel::Prepare() { return RET_OK; }

int ResizeGradDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  const int batch = input->Batch();
  const int channel = input->Channel();
  const int in_height = input->Height();
  const int in_width = input->Width();
  const int out_height = output->Height();
  const int out_width = output->Width();
  if (batch <= 0 || channel <= 0 || in_height <= 0 || in_width <= 0 || out_height <= 0 || out_width <= 0) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel invalid shape.";
    return RET_ERROR;
  }
  const float height_scale = Scaling(out_height, in_height, param_->align_corners_);
  const float width_scale = Scaling(out_width, in_width, param_->align_corners_);
  int mode = 0;
  if (MapMethod(param_->method, &mode) != RET_OK) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel invalid method.";
    return RET_ERROR;
  }

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "ResizeGradDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  // resize_grad accumulates contributions into output; start from a zeroed buffer like the CPU kernel.
  const size_t out_bytes = static_cast<size_t>(output->ElementsNum()) * lite::DataTypeSize(output->data_type());
  std::memset(output->MutableData(), 0, out_bytes);

  const int format = MapFormat(input->format());
  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret =
    resize_grad_func(in_ptr, out_ptr, batch, channel, format, param_->align_corners_ ? 1 : 0, in_height, in_width,
                     out_height, out_width, height_scale, width_scale, mode, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ResizeGrad, DSPKernelCreator<ResizeGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ResizeGrad, DSPKernelCreator<ResizeGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
