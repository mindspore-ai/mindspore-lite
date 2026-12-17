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
#include "src/litert/kernel/dsp/kernel/maxpool_fusion.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/pooling_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_MaxPoolFusion;

namespace mindspore::kernel {
namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The device walks the buffer as [batch][height][width][channel].
constexpr size_t kPoolRank = 4;
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
// The device clips every window maximum into [minf, maxf]. A pool that does not clip is given the extremes of its own
// width: the extremes of float overflow the half width the device narrows them to, which turns the clip into a
// not-a-number rather than an identity (measured on the FT04 image, where an fp16 pool handed them comes back nan).
// avg_pool_fusion.cc hands the same clip the float extremes for both widths and its fp16 case passes, so the two pools
// reach the device through a different narrowing; this one keeps the half extremes.
constexpr float kNoClipLower = -65504.0f;
constexpr float kNoClipUpper = 65504.0f;
constexpr float kClipAtZero = 0.0f;
constexpr float kRelu6UpperBound = 6.0f;
constexpr int kGlobalStride = 1;

bool IsSupportedMaxPoolDtype(TypeId dtype) {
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

int MaxPoolFusionDSPKernel::Prepare() { return ResolveGeometry(); }

int MaxPoolFusionDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int MaxPoolFusionDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "MaxPoolFusion kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "MaxPoolFusion expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "MaxPoolFusion expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInIdx], out_tensors_[kOutIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "MaxPoolFusion " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedMaxPoolDtype(data_type)) {
    MS_LOG(ERROR) << "MaxPoolFusion unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (tensors[1]->data_type() != data_type) {
    MS_LOG(ERROR) << "MaxPoolFusion output dtype " << static_cast<int>(tensors[1]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (tensors[0]->shape().size() != kPoolRank || tensors[1]->shape().size() != kPoolRank) {
    MS_LOG(ERROR) << "MaxPoolFusion reads the buffer as [batch][height][width][channel], got rank "
                  << tensors[0]->shape().size() << " and " << tensors[1]->shape().size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int MaxPoolFusionDSPKernel::ResolveClipBounds() {
  const auto *param = reinterpret_cast<const PoolingParameter *>(op_parameter_);
  clip_lower_ = kNoClipLower;
  clip_upper_ = kNoClipUpper;
  if (in_tensors_[kInIdx]->data_type() == kNumberTypeFloat32) {
    clip_lower_ = -FLT_MAX;
    clip_upper_ = FLT_MAX;
  }
  if (param->act_type_ == ActType_Relu) {
    clip_lower_ = kClipAtZero;
  } else if (param->act_type_ == ActType_Relu6) {
    clip_lower_ = kClipAtZero;
    clip_upper_ = kRelu6UpperBound;
  } else if (param->act_type_ != ActType_No) {
    MS_LOG(ERROR) << "MaxPoolFusion carries activation " << static_cast<int>(param->act_type_)
                  << ", which the device does not apply to a pool.";
    return RET_ERROR;
  }
  return RET_OK;
}

int MaxPoolFusionDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const PoolingParameter *>(op_parameter_);
  const auto &in_shape = in_tensors_[kInIdx]->shape();
  const std::array<int64_t, kPoolRank> extents = {in_shape[kBatchDim], in_shape[kHeightDim], in_shape[kWidthDim],
                                                  in_shape[kChannelDim]};
  const auto bad_extent = std::find_if(extents.begin(), extents.end(), [](int64_t extent) { return extent <= 0; });
  if (bad_extent != extents.end()) {
    MS_LOG(ERROR) << "MaxPoolFusion input holds an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  batch_ = static_cast<int>(extents[0]);
  input_h_ = static_cast<int>(extents[1]);
  input_w_ = static_cast<int>(extents[2]);
  channel_ = static_cast<int>(extents[3]);
  // A global pool reduces the whole plane, so the window becomes the input itself.
  window_h_ = param->global_ ? input_h_ : param->window_h_;
  window_w_ = param->global_ ? input_w_ : param->window_w_;
  const int stride_h = param->global_ ? kGlobalStride : param->stride_h_;
  const int stride_w = param->global_ ? kGlobalStride : param->stride_w_;
  const std::array<int, 4> positives = {window_h_, window_w_, stride_h, stride_w};
  const auto bad_setting = std::find_if(positives.begin(), positives.end(), [](int value) { return value <= 0; });
  if (bad_setting != positives.end()) {
    MS_LOG(ERROR) << "MaxPoolFusion has a window or stride setting of " << *bad_setting << ".";
    return RET_ERROR;
  }
  // The padding a same pool uses comes out of the window and the plane at run time, so it cannot be handed to the
  // device as a pair of numbers.
  if (param->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "MaxPoolFusion cannot use Pad_same padding, it is derived at runtime.";
    return RET_ERROR;
  }
  // The device takes one padding pair and applies it to both sides of each axis, so a pool that pads its right or
  // bottom edge differently would read a window it was not given.
  if (param->pad_d_ != param->pad_u_ || param->pad_r_ != param->pad_l_) {
    MS_LOG(ERROR) << "MaxPoolFusion pads by " << param->pad_u_ << "/" << param->pad_d_ << " and " << param->pad_l_
                  << "/" << param->pad_r_ << "; the device applies one pair to both edges.";
    return RET_ERROR;
  }
  const std::array<int, 4> pads = {param->pad_u_, param->pad_d_, param->pad_l_, param->pad_r_};
  const auto negative_pad = std::find_if(pads.begin(), pads.end(), [](int pad) { return pad < 0; });
  if (negative_pad != pads.end()) {
    MS_LOG(ERROR) << "MaxPoolFusion pads by " << *negative_pad << ".";
    return RET_ERROR;
  }
  // The span a window has to cover on the padded plane. It is summed and checked before the division: integer division
  // truncates towards zero, so a span of -2 over a stride of 3 would round up to an output of one and hand the device a
  // window taller than the plane it reads.
  const int span_h = input_h_ + param->pad_u_ + param->pad_d_ - window_h_;
  const int span_w = input_w_ + param->pad_l_ + param->pad_r_ - window_w_;
  if (span_h < 0 || span_w < 0) {
    MS_LOG(ERROR) << "MaxPoolFusion windows of " << window_h_ << "x" << window_w_ << " do not fit the " << input_h_
                  << "x" << input_w_ << " plane padded by " << param->pad_u_ << "/" << param->pad_l_ << ".";
    return RET_ERROR;
  }
  output_h_ = span_h / stride_h + 1;
  output_w_ = span_w / stride_w + 1;
  if (CheckOutputShape() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveClipBounds();
}

int MaxPoolFusionDSPKernel::CheckOutputShape() const {
  const auto &out_shape = out_tensors_[kOutIdx]->shape();
  const std::array<int64_t, kPoolRank> expected = {batch_, output_h_, output_w_, channel_};
  for (size_t dim = 0; dim < kPoolRank; ++dim) {
    if (out_shape[dim] != expected[dim]) {
      MS_LOG(ERROR) << "MaxPoolFusion output dimension " << dim << " is " << out_shape[dim] << " against the "
                    << expected[dim] << " the window and the plane give.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int MaxPoolFusionDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "MaxPoolFusion DSP allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "MaxPoolFusion input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "MaxPoolFusion device pointer for " << (input_ptr == 0 ? "input" : "output") << " is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const PoolingParameter *>(op_parameter_);
  const int stride_h = param->global_ ? kGlobalStride : param->stride_h_;
  const int stride_w = param->global_ ? kGlobalStride : param->stride_w_;
  const int ret = maxpool_fusion_func(input_ptr, output_ptr, batch_, input_h_, input_w_, channel_, window_h_, window_w_,
                                      output_h_, output_w_, stride_h, stride_w, param->pad_u_, param->pad_l_,
                                      clip_lower_, clip_upper_, static_cast<unsigned int>(core_mask_),
                                      static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "MaxPoolFusion run failed, ret=" << ret << ", batch=" << batch_ << ", " << input_h_ << "x"
                  << input_w_ << " -> " << output_h_ << "x" << output_w_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_MaxPoolFusion, DSPKernelCreator<MaxPoolFusionDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_MaxPoolFusion, DSPKernelCreator<MaxPoolFusionDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: fp64 activations, registered for that image as operator_config.yaml lists them. The contract here serves
// the widths above, so a node of this width is turned down by CheckSpecs and stays on the CPU until it has been
// exercised on the board that carries the kernel.
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_MaxPoolFusion, DSPKernelCreator<MaxPoolFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
