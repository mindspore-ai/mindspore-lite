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

#include "src/litert/kernel/dsp/kernel/conv2d_transpose.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Conv2dTransposeFusion;

namespace mindspore::kernel {

namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kWeightIdx = 1;
constexpr size_t kBiasIdx = 2;
constexpr size_t kOutIdx = 0;
// The tensors of a 2-D transposed conv are four-dimensional: batch, height, width and channel.
constexpr size_t kTensorRank = 4;
constexpr size_t kTensorCount = 3;
// The extents and the settings the DSP walks with: the batch, the two sides and the channels of both
// tensors, and the kernel, stride and dilation pair of each dimension plus the group.
constexpr size_t kExtentCount = 7;
constexpr size_t kSettingCount = 7;
constexpr size_t kPadCount = 4;
// A transposed conv may name cells to add at the far end of the output. conv2d_transpose_func has no
// argument for them, so only the plain extent is expressible.
constexpr int kNoExtraOutputPad = 0;
// One pad per dimension reaches the DSP, applied to both ends.
constexpr int kBothEndsOfADimension = 2;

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

const lite::Tensor *Conv2dTransposeDSPKernel::Input() const {
  return in_tensors_.size() > kInputIdx ? in_tensors_[kInputIdx] : nullptr;
}

const lite::Tensor *Conv2dTransposeDSPKernel::Weight() const {
  return in_tensors_.size() > kWeightIdx ? in_tensors_[kWeightIdx] : nullptr;
}

const lite::Tensor *Conv2dTransposeDSPKernel::Bias() const {
  if (in_tensors_.size() <= kBiasIdx) {
    return nullptr;
  }
  return in_tensors_[kBiasIdx];
}

const lite::Tensor *Conv2dTransposeDSPKernel::Output() const {
  return out_tensors_.size() > kOutIdx ? out_tensors_[kOutIdx] : nullptr;
}

int Conv2dTransposeDSPKernel::Prepare() { return Resolve(); }

int Conv2dTransposeDSPKernel::CheckSpecs() { return Resolve(); }

int64_t Conv2dTransposeDSPKernel::TransposedSize(int in_size, int kernel_size, int stride, int pad, int dilation) {
  // A cell of the input spreads its value over a window of (kernel - 1) * dilation + 1 output cells,
  // the windows of input cells i steps apart, minus what the padding cuts off at both ends.
  const int64_t window = static_cast<int64_t>(kernel_size - 1) * dilation + 1;
  const int64_t spread = static_cast<int64_t>(in_size - 1) * stride;
  return spread + window - static_cast<int64_t>(kBothEndsOfADimension) * pad;
}

int Conv2dTransposeDSPKernel::Resolve() {
  param_ = reinterpret_cast<ConvParameter *>(op_parameter_);
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckGeometry() != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2dTransposeDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2 && in_tensors_.size() != INPUT_TENSOR_SIZE_3) {
    MS_LOG(ERROR) << "Conv2dTranspose takes an input and a filter, and a bias when the graph carries one, got "
                  << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Conv2dTranspose writes one tensor, got " << out_tensors_.size() << " outputs.";
    return RET_ERROR;
  }
  if (Input() == nullptr || Weight() == nullptr || Output() == nullptr) {
    MS_LOG(ERROR) << "Conv2dTranspose tensor is null.";
    return RET_ERROR;
  }
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Conv2dTranspose parameter is null.";
    return RET_ERROR;
  }
  const auto dtype = Input()->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "Conv2dTranspose input type " << static_cast<int>(dtype) << " has no DSP kernel.";
    return RET_ERROR;
  }
  // conv2d_transpose_func picks one DSP kernel for all three tensors, so they have to be of one type.
  if (Weight()->data_type() != dtype || Output()->data_type() != dtype) {
    MS_LOG(ERROR) << "Conv2dTranspose filter or output type differs from the input type.";
    return RET_ERROR;
  }
  auto *bias = Bias();
  if (bias != nullptr && bias->data_type() != dtype) {
    MS_LOG(ERROR) << "Conv2dTranspose bias type differs from the input type.";
    return RET_ERROR;
  }
  if (bias != nullptr && (bias->shape().size() != 1 || bias->ElementsNum() != Output()->Channel())) {
    MS_LOG(ERROR) << "Conv2dTranspose bias must have one element per output channel.";
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2dTransposeDSPKernel::CheckPads() const {
  // The DSP is handed one pad per dimension and puts it at both ends, so an asymmetric pad would shift
  // the result, and Pad_same leaves the amount to be worked out at run time.
  if (param_->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "Conv2dTranspose does not take padding that is derived at run time.";
    return RET_ERROR;
  }
  const std::array<int, kPadCount> pads = {param_->pad_u_, param_->pad_d_, param_->pad_l_, param_->pad_r_};
  const auto bad_pad = std::find_if(pads.begin(), pads.end(), [](int pad) { return pad < 0; });
  if (bad_pad != pads.end()) {
    MS_LOG(ERROR) << "Conv2dTranspose pads with " << *bad_pad << ".";
    return RET_ERROR;
  }
  if (param_->pad_u_ != param_->pad_d_ || param_->pad_l_ != param_->pad_r_) {
    MS_LOG(ERROR) << "Conv2dTranspose needs the same pad at both ends of a dimension.";
    return RET_ERROR;
  }
  if (param_->output_padding_h_ != kNoExtraOutputPad || param_->output_padding_w_ != kNoExtraOutputPad) {
    MS_LOG(ERROR) << "Conv2dTranspose cannot add cells at the far end of the output.";
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2dTransposeDSPKernel::CheckSizes() const {
  // conv2d_transpose_func reads the filter as [in_c, kh, kw, out_c / group].
  const auto &filter = Weight()->shape();
  const std::array<int64_t, kTensorRank> expected_filter = {Input()->Channel(), param_->kernel_h_, param_->kernel_w_,
                                                            Output()->Channel() / param_->group_};
  for (size_t i = 0; i < kTensorRank; ++i) {
    if (expected_filter[i] != filter[i]) {
      MS_LOG(ERROR) << "Conv2dTranspose filter of shape [" << filter[0] << ", " << filter[1] << ", " << filter[2]
                    << ", " << filter[3] << "] is not [" << expected_filter[0] << ", " << expected_filter[1] << ", "
                    << expected_filter[2] << ", " << expected_filter[3] << "].";
      return RET_ERROR;
    }
  }
  // Writing past the output tensor is the one mistake that cannot be contained here, so the extent the
  // DSP would produce has to be the extent the graph resolved.
  const auto height =
    TransposedSize(Input()->Height(), param_->kernel_h_, param_->stride_h_, param_->pad_u_, param_->dilation_h_);
  const auto width =
    TransposedSize(Input()->Width(), param_->kernel_w_, param_->stride_w_, param_->pad_l_, param_->dilation_w_);
  if (height != Output()->Height() || width != Output()->Width()) {
    MS_LOG(ERROR) << "Conv2dTranspose output of " << Output()->Height() << " by " << Output()->Width()
                  << " does not follow from an input of " << Input()->Height() << " by " << Input()->Width();
    return RET_ERROR;
  }
  return RET_OK;
}

int Conv2dTransposeDSPKernel::CheckGeometry() const {
  const std::array<const lite::Tensor *, kTensorCount> tensors = {Input(), Weight(), Output()};
  const auto odd_rank = std::find_if(tensors.begin(), tensors.end(),
                                     [](const lite::Tensor *tensor) { return tensor->shape().size() != kTensorRank; });
  if (odd_rank != tensors.end()) {
    MS_LOG(ERROR) << "Conv2dTranspose runs on four-dimensional tensors.";
    return RET_ERROR;
  }
  const std::array<int, kExtentCount> extents = {Input()->Batch(),   Input()->Height(),  Input()->Width(),
                                                 Input()->Channel(), Output()->Height(), Output()->Width(),
                                                 Output()->Channel()};
  const auto bad_extent = std::find_if(extents.begin(), extents.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != extents.end()) {
    MS_LOG(ERROR) << "Conv2dTranspose takes positive extents, one is " << *bad_extent << ".";
    return RET_ERROR;
  }
  const std::array<int, kSettingCount> settings = {param_->kernel_h_, param_->kernel_w_,   param_->stride_h_,
                                                   param_->stride_w_, param_->dilation_h_, param_->dilation_w_,
                                                   param_->group_};
  const auto bad_setting = std::find_if(settings.begin(), settings.end(), [](int setting) { return setting <= 0; });
  if (bad_setting != settings.end()) {
    MS_LOG(ERROR) << "Conv2dTranspose has a kernel, stride, dilation or group setting of " << *bad_setting << ".";
    return RET_ERROR;
  }
  if (Input()->Channel() % param_->group_ != 0 || Output()->Channel() % param_->group_ != 0) {
    MS_LOG(ERROR) << "Conv2dTranspose group " << param_->group_ << " divides neither " << Input()->Channel()
                  << " input channels nor " << Output()->Channel() << " output channels.";
    return RET_ERROR;
  }
  if (CheckPads() != RET_OK) {
    return RET_ERROR;
  }
  return CheckSizes();
}

int Conv2dTransposeDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so everything is settled again before any pointer goes over.
  if (Resolve() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Conv2dTranspose DSP allocator is null.";
    return RET_ERROR;
  }
  auto *input = Input();
  auto *weight = Weight();
  if (input->data() == nullptr || weight->data() == nullptr || Output()->data() == nullptr) {
    MS_LOG(ERROR) << "Conv2dTranspose tensor data is null.";
    return RET_ERROR;
  }
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t weight_device_ptr = allocator->GetDeviceMemPtr(weight->data());
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(Output()->data());
  if (in_device_ptr == 0 || weight_device_ptr == 0 || out_device_ptr == 0) {
    MS_LOG(ERROR) << "Conv2dTranspose device ptr is null.";
    return RET_ERROR;
  }
  // The bias is optional: a third tensor carries it, otherwise the DSP is given a null pointer.
  uint64_t bias_device_ptr = 0;
  auto *bias = Bias();
  if (bias != nullptr) {
    bias_device_ptr = allocator->GetDeviceMemPtr(bias->data());
    if (bias_device_ptr == 0) {
      MS_LOG(ERROR) << "Conv2dTranspose bias device ptr is null.";
      return RET_ERROR;
    }
  }
  // The device adds into the output rather than writing it, so whatever the buffer held would otherwise
  // count as part of the result; the output is taken from the tensor list to be written through.
  auto *output = out_tensors_[kOutIdx];
  const size_t output_bytes = static_cast<size_t>(output->ElementsNum()) * lite::DataTypeSize(output->data_type());
  std::memset(output->MutableData(), 0, output_bytes);
  const auto dtype = input->data_type();
  const int ret = conv2d_transpose_func(
    in_device_ptr, weight_device_ptr, bias_device_ptr, out_device_ptr, input->Batch(), input->Height(), input->Width(),
    input->Channel(), Output()->Height(), Output()->Width(), Output()->Channel(), param_->kernel_h_, param_->kernel_w_,
    param_->stride_h_, param_->stride_w_, param_->pad_u_, param_->pad_l_, param_->dilation_h_, param_->dilation_w_,
    param_->group_, static_cast<unsigned int>(core_mask_), static_cast<int>(dtype), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Conv2dTranspose run failed, dtype=" << static_cast<int>(dtype) << ", ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Conv2dTransposeFusion, DSPKernelCreator<Conv2dTransposeDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Conv2dTransposeFusion, DSPKernelCreator<Conv2dTransposeDSPKernel>)
#endif
}  // namespace mindspore::kernel
