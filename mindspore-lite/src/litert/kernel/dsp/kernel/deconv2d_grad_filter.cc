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

#include "src/litert/kernel/dsp/kernel/deconv2d_grad_filter.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DeConv2DGradFilter;

namespace mindspore::kernel {

namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kXIdx = 1;
constexpr size_t kOutIdx = 0;
// A transposed convolution works on [batch, height, width, channel], and the filter whose gradient this
// is reads [output channel, kernel height, kernel width, input channel].
constexpr size_t kTensorRank = 4;
// The settings deconv2d_grad_filter_func walks with an int, so none of them may be zero or negative.
constexpr size_t kSettingCount = 6;
constexpr size_t kPadCount = 4;
// One pad per dimension reaches the DSP, applied to both ends.
constexpr int kBothEndsOfADimension = 2;
// The buffer of a filter gradient is one block per output channel, laid out in order; a case split into
// several groups is laid out group by group, which no argument here names.
constexpr int kSingleGroup = 1;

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
}  // namespace

const lite::Tensor *DeConv2DGradFilterDSPKernel::Gradient() const {
  return in_tensors_.size() > kDyIdx ? in_tensors_[kDyIdx] : nullptr;
}

const lite::Tensor *DeConv2DGradFilterDSPKernel::Input() const {
  return in_tensors_.size() > kXIdx ? in_tensors_[kXIdx] : nullptr;
}

const lite::Tensor *DeConv2DGradFilterDSPKernel::Filter() const {
  return out_tensors_.size() > kOutIdx ? out_tensors_[kOutIdx] : nullptr;
}

int DeConv2DGradFilterDSPKernel::Prepare() { return Resolve(); }

int DeConv2DGradFilterDSPKernel::CheckSpecs() { return Resolve(); }

int64_t DeConv2DGradFilterDSPKernel::TransposedSize(int in_size, int kernel_size, int stride, int pad, int dilation) {
  // A cell of the input spreads its value over a window of (kernel - 1) * dilation + 1 output cells, the
  // windows of input cells stride steps apart, minus what the padding cuts off at both ends.
  const int64_t window = static_cast<int64_t>(kernel_size - 1) * dilation + 1;
  const int64_t spread = static_cast<int64_t>(in_size - 1) * stride;
  return spread + window - static_cast<int64_t>(kBothEndsOfADimension) * pad;
}

int DeConv2DGradFilterDSPKernel::Resolve() {
  param_ = reinterpret_cast<ConvParameter *>(op_parameter_);
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return CheckGeometry();
}

int DeConv2DGradFilterDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "DeConv2DGradFilter needs the gradient and the input of the forward pass, got "
                  << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "DeConv2DGradFilter writes one filter, got " << out_tensors_.size() << " outputs.";
    return RET_ERROR;
  }
  if (Gradient() == nullptr || Input() == nullptr || Filter() == nullptr) {
    MS_LOG(ERROR) << "DeConv2DGradFilter has a null tensor.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "DeConv2DGradFilter kernel parameter is null.";
    return RET_ERROR;
  }
  // deconv2d_grad_filter_func builds one kernel name from a single dtype, so all three tensors are read
  // in that width.
  const auto dtype = Gradient()->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "DeConv2DGradFilter input type " << static_cast<int>(dtype) << " has no DSP kernel.";
    return RET_ERROR;
  }
  if (Input()->data_type() != dtype || Filter()->data_type() != dtype) {
    MS_LOG(ERROR) << "DeConv2DGradFilter needs one dtype for all three: gradient " << static_cast<int>(dtype)
                  << ", input " << static_cast<int>(Input()->data_type()) << ", filter "
                  << static_cast<int>(Filter()->data_type()) << ".";
    return RET_ERROR;
  }
  if (Gradient()->shape().size() != kTensorRank || Input()->shape().size() != kTensorRank ||
      Filter()->shape().size() != kTensorRank) {
    MS_LOG(ERROR) << "DeConv2DGradFilter runs on four-dimensional tensors: gradient rank " << Gradient()->shape().size()
                  << ", input rank " << Input()->shape().size() << ", filter rank " << Filter()->shape().size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int DeConv2DGradFilterDSPKernel::CheckGeometry() {
  batch_ = Gradient()->Batch();
  if (batch_ != Input()->Batch()) {
    MS_LOG(ERROR) << "DeConv2DGradFilter batch differs: gradient " << batch_ << ", input " << Input()->Batch() << ".";
    return RET_ERROR;
  }
  // The DSP names its sizes after the conv this is the gradient of, so input_* are the extents of the
  // second tensor and output_* those of the gradient.
  input_h_ = Input()->Height();
  input_w_ = Input()->Width();
  input_channel_ = Input()->Channel();
  output_h_ = Gradient()->Height();
  output_w_ = Gradient()->Width();
  output_channel_ = Gradient()->Channel();
  const std::array<int64_t, kTensorRank> in_extents = {batch_, input_h_, input_w_, input_channel_};
  const auto bad_in = std::find_if(in_extents.begin(), in_extents.end(), [](int64_t extent) { return extent <= 0; });
  if (bad_in != in_extents.end()) {
    MS_LOG(ERROR) << "DeConv2DGradFilter has an input extent of " << *bad_in << ".";
    return RET_ERROR;
  }
  const std::array<int64_t, kTensorRank> dy_extents = {batch_, output_h_, output_w_, output_channel_};
  const auto bad_dy = std::find_if(dy_extents.begin(), dy_extents.end(), [](int64_t extent) { return extent <= 0; });
  if (bad_dy != dy_extents.end()) {
    MS_LOG(ERROR) << "DeConv2DGradFilter has a gradient extent of " << *bad_dy << ".";
    return RET_ERROR;
  }
  const std::array<int, kSettingCount> positives = {param_->kernel_h_, param_->kernel_w_,   param_->stride_h_,
                                                    param_->stride_w_, param_->dilation_h_, param_->dilation_w_};
  const auto bad_setting = std::find_if(positives.begin(), positives.end(), [](int value) { return value <= 0; });
  if (bad_setting != positives.end()) {
    MS_LOG(ERROR) << "DeConv2DGradFilter has a kernel, stride or dilation setting of " << *bad_setting << ".";
    return RET_ERROR;
  }
  if (param_->group_ != kSingleGroup) {
    MS_LOG(ERROR) << "DeConv2DGradFilter lays a grouped filter out by groups, which the DSP is not told.";
    return RET_ERROR;
  }
  if (param_->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "DeConv2DGradFilter cannot use Pad_same padding, it is derived at runtime.";
    return RET_ERROR;
  }
  const std::array<int, kPadCount> pads = {param_->pad_u_, param_->pad_d_, param_->pad_l_, param_->pad_r_};
  const auto bad_pad = std::find_if(pads.begin(), pads.end(), [](int pad) { return pad < 0; });
  if (bad_pad != pads.end()) {
    MS_LOG(ERROR) << "DeConv2DGradFilter pads with " << *bad_pad << ".";
    return RET_ERROR;
  }
  if (param_->pad_u_ != param_->pad_d_ || param_->pad_l_ != param_->pad_r_) {
    MS_LOG(ERROR) << "DeConv2DGradFilter needs the same pad at both ends of a dimension.";
    return RET_ERROR;
  }
  // The gradient and the input are two views of one forward pass. Where the size of the gradient does not
  // follow from the size of the input and these settings, the walk over the windows leaves the buffer.
  const int64_t expected_h =
    TransposedSize(input_h_, param_->kernel_h_, param_->stride_h_, param_->pad_u_, param_->dilation_h_);
  const int64_t expected_w =
    TransposedSize(input_w_, param_->kernel_w_, param_->stride_w_, param_->pad_l_, param_->dilation_w_);
  if (expected_h != output_h_ || expected_w != output_w_) {
    MS_LOG(ERROR) << "DeConv2DGradFilter gradient is " << output_h_ << " by " << output_w_ << ", a transposed conv of "
                  << input_h_ << " by " << input_w_ << " gives " << expected_h << " by " << expected_w << ".";
    return RET_ERROR;
  }
  // The filter the DSP fills is [output channel, kernel height, kernel width, input channel], one of each
  // of those extents in that order.
  const std::array<int64_t, kTensorRank> expected_filter = {output_channel_, param_->kernel_h_, param_->kernel_w_,
                                                            input_channel_};
  const auto &filter_shape = Filter()->shape();
  for (size_t i = 0; i < kTensorRank; ++i) {
    if (expected_filter[i] > std::numeric_limits<int>::max() || expected_filter[i] != filter_shape[i]) {
      MS_LOG(ERROR) << "DeConv2DGradFilter filter extent " << filter_shape[i] << " at dimension " << i << " should be "
                    << expected_filter[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int DeConv2DGradFilterDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the geometry is settled again before any pointer goes over.
  if (Resolve() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "DeConv2DGradFilter DSP allocator is null.";
    return RET_ERROR;
  }
  auto *dy = Gradient();
  auto *x = Input();
  auto *dw = Filter();
  if (dy->data() == nullptr || x->data() == nullptr || dw->data() == nullptr) {
    MS_LOG(ERROR) << "DeConv2DGradFilter tensor data is null.";
    return RET_ERROR;
  }
  const uint64_t dy_device_ptr = allocator->GetDeviceMemPtr(dy->data());
  const uint64_t x_device_ptr = allocator->GetDeviceMemPtr(x->data());
  const uint64_t dw_device_ptr = allocator->GetDeviceMemPtr(dw->data());
  if (dy_device_ptr == 0 || x_device_ptr == 0 || dw_device_ptr == 0) {
    MS_LOG(ERROR) << "DeConv2DGradFilter device ptr is null.";
    return RET_ERROR;
  }
  // The device adds into the filter rather than writing it, so whatever the buffer held would otherwise
  // count as gradient; it is taken from the tensor list to be written through.
  auto *filter = out_tensors_[kOutIdx];
  const size_t filter_bytes = static_cast<size_t>(filter->ElementsNum()) * lite::DataTypeSize(filter->data_type());
  std::memset(filter->MutableData(), 0, filter_bytes);
  const auto dtype = dy->data_type();
  const int ret = deconv2d_grad_filter_func(
    dy_device_ptr, x_device_ptr, dw_device_ptr, batch_, input_h_, input_w_, input_channel_, output_h_, output_w_,
    output_channel_, param_->kernel_h_, param_->kernel_w_, param_->stride_h_, param_->stride_w_, param_->pad_u_,
    param_->pad_l_, param_->dilation_h_, param_->dilation_w_, param_->group_, static_cast<unsigned int>(core_mask_),
    static_cast<int>(dtype), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "DeConv2DGradFilter run failed, dtype=" << static_cast<int>(dtype) << ", ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_DeConv2DGradFilter, DSPKernelCreator<DeConv2DGradFilterDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 also has an hp_deconv_grad_filter kernel; the armc configuration lists no half precision filter
// for FT78, so that device keeps the fp32 registration above and nothing of its own.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_DeConv2DGradFilter, DSPKernelCreator<DeConv2DGradFilterDSPKernel>)
#endif
}  // namespace mindspore::kernel
