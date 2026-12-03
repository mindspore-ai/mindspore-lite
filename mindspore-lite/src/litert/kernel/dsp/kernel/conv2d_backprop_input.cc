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

#include "src/litert/kernel/dsp/kernel/conv2d_backprop_input.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/conv_parameter.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Conv2DBackpropInputFusion;

namespace mindspore::kernel {

namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kWeightIdx = 1;
constexpr size_t kOutIdx = 0;
// The shape of the input the forward pass took may arrive as a third input; its extents are already in the
// tensor shapes, so it is accepted and left unread.
constexpr size_t kMinInputCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kMaxInputCount = INPUT_TENSOR_SIZE_3;
// A convolution works on [batch, height, width, channel], and the filter both the forward pass and
// this gradient read is [output channel, input channel, kernel height, kernel width].
constexpr int kConvRank = 4;
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
// The settings conv2d_backprop_input_func walks with an int, so none of them may be zero or negative.
constexpr size_t kSettingCount = 6;
constexpr size_t kPadCount = 4;
}  // namespace

const lite::Tensor *Conv2DBackpropInputDSPKernel::Dy() const {
  return in_tensors_.size() > kDyIdx ? in_tensors_[kDyIdx] : nullptr;
}

const lite::Tensor *Conv2DBackpropInputDSPKernel::Weight() const {
  return in_tensors_.size() > kWeightIdx ? in_tensors_[kWeightIdx] : nullptr;
}

const lite::Tensor *Conv2DBackpropInputDSPKernel::Dx() const {
  return out_tensors_.size() > kOutIdx ? out_tensors_[kOutIdx] : nullptr;
}

int Conv2DBackpropInputDSPKernel::Prepare() { return ResolveGeometry(); }

int Conv2DBackpropInputDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int Conv2DBackpropInputDSPKernel::CheckTensors() const {
  // The gradient and the filter come first; a graph built by the converter carries the shape of the input the
  // forward pass took beside them. The extents are already in the tensor shapes, so a third tensor is not
  // read, but a kernel that only took two would never be selected for such a graph.
  if (in_tensors_.size() < kMinInputCount || in_tensors_.size() > kMaxInputCount) {
    MS_LOG(ERROR) << "Conv2DBackpropInput takes the incoming gradient, the filter and an optional shape, got "
                  << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Conv2DBackpropInput expects 1 output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (Dy() == nullptr || Weight() == nullptr || Dx() == nullptr) {
    MS_LOG(ERROR) << "Conv2DBackpropInput has a null tensor.";
    return RET_ERROR;
  }
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Conv2DBackpropInput kernel parameter is null.";
    return RET_ERROR;
  }
  // One filter is walked for every position of the gradient, so all three are read in one width.
  const auto data_type = Dy()->data_type();
  if (data_type != kNumberTypeFloat32 && data_type != kNumberTypeFloat16) {
    MS_LOG(ERROR) << "Conv2DBackpropInput unsupported dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (Weight()->data_type() != data_type || Dx()->data_type() != data_type) {
    MS_LOG(ERROR) << "Conv2DBackpropInput needs one dtype for all three: gradient " << static_cast<int>(data_type)
                  << ", filter " << static_cast<int>(Weight()->data_type()) << ", input gradient "
                  << static_cast<int>(Dx()->data_type()) << ".";
    return RET_ERROR;
  }
  if (static_cast<int>(Dy()->shape().size()) != kConvRank || static_cast<int>(Dx()->shape().size()) != kConvRank ||
      static_cast<int>(Weight()->shape().size()) != kConvRank) {
    MS_LOG(ERROR) << "Conv2DBackpropInput expects 4D tensors: gradient rank " << Dy()->shape().size() << ", input rank "
                  << Dx()->shape().size() << ", filter rank " << Weight()->shape().size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2DBackpropInputDSPKernel::ForwardOutSize(const AxisSpan &axis) {
  // The span one filter row covers, and the forward output size that follows from it. A span the
  // padded input cannot hold leaves no window at all, which no graph of ours reaches: reporting 0
  // there keeps the mismatch log honest instead of letting a division round up to one.
  const int64_t span = static_cast<int64_t>(axis.kernel_size - 1) * axis.dilation + 1;
  const int64_t room = static_cast<int64_t>(axis.in_size) + axis.pad_begin + axis.pad_end;
  if (room < span) {
    return 0;
  }
  return static_cast<int>((room - span) / axis.stride) + 1;
}

int Conv2DBackpropInputDSPKernel::CheckGeometry() {
  const auto &dy_shape = Dy()->shape();
  const auto &dx_shape = Dx()->shape();
  batch_ = dx_shape[kBatchDim];
  if (batch_ != dy_shape[kBatchDim]) {
    MS_LOG(ERROR) << "Conv2DBackpropInput batch differs: gradient " << dy_shape[kBatchDim] << ", input " << batch_
                  << ".";
    return RET_ERROR;
  }
  // The DSP names its sizes after the forward conv, so input_* are the sizes of this kernel's output.
  input_h_ = dx_shape[kHeightDim];
  input_w_ = dx_shape[kWidthDim];
  input_channel_ = dx_shape[kChannelDim];
  output_h_ = dy_shape[kHeightDim];
  output_w_ = dy_shape[kWidthDim];
  output_channel_ = dy_shape[kChannelDim];
  const std::array<int, kConvRank> in_extents = {batch_, input_h_, input_w_, input_channel_};
  const auto bad_in = std::find_if(in_extents.begin(), in_extents.end(), [](int extent) { return extent <= 0; });
  if (bad_in != in_extents.end()) {
    MS_LOG(ERROR) << "Conv2DBackpropInput has an input extent of " << *bad_in << ".";
    return RET_ERROR;
  }
  const std::array<int, kConvRank> dy_extents = {batch_, output_h_, output_w_, output_channel_};
  const auto bad_dy = std::find_if(dy_extents.begin(), dy_extents.end(), [](int extent) { return extent <= 0; });
  if (bad_dy != dy_extents.end()) {
    MS_LOG(ERROR) << "Conv2DBackpropInput has a gradient extent of " << *bad_dy << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2DBackpropInputDSPKernel::CheckWeight() const {
  auto *param = reinterpret_cast<ConvParameter *>(op_parameter_);
  const auto &weight_shape = Weight()->shape();
  // The filter is one block per output channel, over the input channels of its own group, then the kernel
  // window: [output channel, input channel / group, kernel height, kernel width], the order armc's own case
  // for this gradient indexes. Every extent is compared rather than the element total, because a filter of
  // the right total but another shape would be walked with strides that read the neighbouring channel's
  // values: silently, and without ever leaving the buffer.
  const std::array<int64_t, kConvRank> expected = {
    output_channel_, static_cast<int64_t>(input_channel_) / param->group_, param->kernel_h_, param->kernel_w_};
  for (size_t i = 0; i < kConvRank; ++i) {
    if (expected[i] <= 0 || static_cast<int64_t>(weight_shape[i]) != expected[i]) {
      MS_LOG(ERROR) << "Conv2DBackpropInput filter extent " << weight_shape[i] << " at dimension " << i << " should be "
                    << expected[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int Conv2DBackpropInputDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<ConvParameter *>(op_parameter_);
  // conv2d_backprop_input_func rejects a group that does not divide both channel counts.
  const int group = param->group_;
  if (group <= 0 || input_channel_ % group != 0 || output_channel_ % group != 0) {
    MS_LOG(ERROR) << "Conv2DBackpropInput group " << group << " does not divide the channels " << input_channel_
                  << " and " << output_channel_ << ".";
    return RET_ERROR;
  }
  const std::array<int, kSettingCount> positives = {param->kernel_h_, param->kernel_w_,   param->stride_h_,
                                                    param->stride_w_, param->dilation_h_, param->dilation_w_};
  const auto bad_setting = std::find_if(positives.begin(), positives.end(), [](int value) { return value <= 0; });
  if (bad_setting != positives.end()) {
    MS_LOG(ERROR) << "Conv2DBackpropInput has a kernel, stride or dilation setting of " << *bad_setting << ".";
    return RET_ERROR;
  }
  // The pads handed to the DSP are these fields as they stand. Under Pad_same the padding a forward
  // conv really uses is derived at runtime and the fields can still say 0, which would scatter the
  // gradient onto cells the forward pass cropped. conv2d.cc declines the same shape of case, so both
  // kernels make the scheduler see the same contract.
  if (param->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "Conv2DBackpropInput cannot use Pad_same padding, it is derived at runtime.";
    return RET_ERROR;
  }
  const std::array<int, kPadCount> pads = {param->pad_u_, param->pad_d_, param->pad_l_, param->pad_r_};
  const auto bad_pad = std::find_if(pads.begin(), pads.end(), [](int pad) { return pad < 0; });
  if (bad_pad != pads.end()) {
    MS_LOG(ERROR) << "Conv2DBackpropInput pads with " << *bad_pad << ".";
    return RET_ERROR;
  }
  // The gradient is what the forward conv produced. Where its size does not follow from the input
  // size and these settings, the walk back to the input cells leaves the buffer they describe.
  const int expected_h =
    ForwardOutSize({input_h_, param->kernel_h_, param->stride_h_, param->pad_u_, param->pad_d_, param->dilation_h_});
  const int expected_w =
    ForwardOutSize({input_w_, param->kernel_w_, param->stride_w_, param->pad_l_, param->pad_r_, param->dilation_w_});
  if (expected_h != output_h_ || expected_w != output_w_) {
    MS_LOG(ERROR) << "Conv2DBackpropInput gradient is " << output_h_ << " by " << output_w_ << ", a forward conv of "
                  << input_h_ << " by " << input_w_ << " gives " << expected_h << " by " << expected_w << ".";
    return RET_ERROR;
  }
  return CheckWeight();
}

int Conv2DBackpropInputDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may
  // skip Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Conv2DBackpropInput DSP allocator is null.";
    return RET_ERROR;
  }
  auto *dy = Dy();
  auto *weight = Weight();
  auto *dx = Dx();
  if (dy->data() == nullptr || weight->data() == nullptr || dx->data() == nullptr) {
    MS_LOG(ERROR) << "Conv2DBackpropInput tensor data is null.";
    return RET_ERROR;
  }
  const uint64_t dy_device_ptr = allocator->GetDeviceMemPtr(dy->data());
  const uint64_t weight_device_ptr = allocator->GetDeviceMemPtr(weight->data());
  const uint64_t dx_device_ptr = allocator->GetDeviceMemPtr(dx->data());
  if (dy_device_ptr == 0 || weight_device_ptr == 0 || dx_device_ptr == 0) {
    MS_LOG(ERROR) << "Conv2DBackpropInput device ptr is null.";
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<ConvParameter *>(op_parameter_);
  const auto data_type = dy->data_type();
  const int ret = conv2d_backprop_input_func(
    dy_device_ptr, weight_device_ptr, dx_device_ptr, batch_, input_h_, input_w_, input_channel_, output_h_, output_w_,
    output_channel_, param->kernel_h_, param->kernel_w_, param->stride_h_, param->stride_w_, param->pad_u_,
    param->pad_d_, param->pad_l_, param->pad_r_, param->dilation_h_, param->dilation_w_, param->group_,
    static_cast<unsigned int>(core_mask_), static_cast<int>(data_type), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Conv2DBackpropInput run failed, dtype=" << static_cast<int>(data_type) << ", ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Conv2DBackpropInputFusion,
           DSPKernelCreator<Conv2DBackpropInputDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 also has an hp_conv2d_backprop_input kernel; the armc configuration lists no half precision
// filter for FT78, so that device keeps the fp32 registration above and nothing of its own.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Conv2DBackpropInputFusion,
           DSPKernelCreator<Conv2DBackpropInputDSPKernel>)
#endif
}  // namespace mindspore::kernel
