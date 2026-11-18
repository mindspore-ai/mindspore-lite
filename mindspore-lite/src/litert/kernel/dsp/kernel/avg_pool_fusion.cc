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

#include "src/litert/kernel/dsp/kernel/avg_pool_fusion.h"
#include <algorithm>
#include <array>
#include <cfloat>
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/pooling_parameter.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_AvgPoolFusion;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
// Average pooling works on [batch, height, width, channel].
constexpr int kPoolRank = 4;
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
// The armc kernel clips the mean of every window into [minf, maxf]. Passing the extremes of float makes
// that clip an identity, which is how ActType_No reaches the device.
constexpr float kNoClipLower = -FLT_MAX;
constexpr float kNoClipUpper = FLT_MAX;
constexpr float kClipAtZero = 0.0f;
constexpr float kRelu6UpperBound = 6.0f;
}  // namespace

const lite::Tensor *AvgPoolFusionDSPKernel::Input() const {
  return in_tensors_.size() > kInIdx ? in_tensors_[kInIdx] : nullptr;
}

const lite::Tensor *AvgPoolFusionDSPKernel::Output() const {
  return out_tensors_.size() > kOutIdx ? out_tensors_[kOutIdx] : nullptr;
}

int AvgPoolFusionDSPKernel::Prepare() { return ResolveGeometry(); }

int AvgPoolFusionDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int AvgPoolFusionDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "AvgPoolFusion kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "AvgPoolFusion expects 1 input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "AvgPoolFusion expects 1 output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx] == nullptr) {
    MS_LOG(ERROR) << "AvgPoolFusion input tensor is null.";
    return RET_ERROR;
  }
  auto *output = Output();
  if (output == nullptr) {
    MS_LOG(ERROR) << "AvgPoolFusion output tensor is null.";
    return RET_ERROR;
  }
  if (static_cast<int>(Input()->shape().size()) != kPoolRank) {
    MS_LOG(ERROR) << "AvgPoolFusion expects an NHWC input, got rank " << Input()->shape().size() << ".";
    return RET_ERROR;
  }
  // One dtype goes in and the same dtype comes out, so a mismatched output would be read as garbage.
  if (output->data_type() != Input()->data_type()) {
    MS_LOG(ERROR) << "AvgPoolFusion input dtype " << Input()->data_type() << " does not match output dtype "
                  << output->data_type() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int AvgPoolFusionDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<PoolingParameter *>(op_parameter_);
  const auto &in_shape = Input()->shape();
  batch_ = in_shape[kBatchDim];
  input_h_ = in_shape[kHeightDim];
  input_w_ = in_shape[kWidthDim];
  channel_ = in_shape[kChannelDim];
  const std::array<int, kPoolRank> extents = {batch_, input_h_, input_w_, channel_};
  const auto bad_extent = std::find_if(extents.begin(), extents.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != extents.end()) {
    MS_LOG(ERROR) << "AvgPoolFusion has an input extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  // A global pool reduces the whole plane, so the window becomes the input itself.
  window_h_ = param->global_ ? input_h_ : param->window_h_;
  window_w_ = param->global_ ? input_w_ : param->window_w_;
  const std::array<int, 4> positives = {window_h_, window_w_, param->stride_h_, param->stride_w_};
  const auto bad_setting = std::find_if(positives.begin(), positives.end(), [](int value) { return value <= 0; });
  if (bad_setting != positives.end()) {
    MS_LOG(ERROR) << "AvgPoolFusion has a window or stride setting of " << *bad_setting << ".";
    return RET_ERROR;
  }
  if (ResolveActBounds() != RET_OK) {
    return RET_ERROR;
  }
  // The DSP averages the samples that fall inside the input and divides by how many there were, while
  // Lite's CPU average divides by the whole window. Under Pad_same the padding a pool really uses is
  // derived at runtime and these fields can still say 0. Both cases would silently change the mean, so
  // the kernel declines them and the scheduler keeps the CPU path, as conv2d.cc does for the same shape.
  if (param->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "AvgPoolFusion cannot use Pad_same padding, it is derived at runtime.";
    return RET_ERROR;
  }
  const std::array<int, 4> pads = {param->pad_u_, param->pad_d_, param->pad_l_, param->pad_r_};
  const auto padded = std::find_if(pads.begin(), pads.end(), [](int pad) { return pad != 0; });
  if (padded != pads.end()) {
    MS_LOG(ERROR) << "AvgPoolFusion only pools without padding, it is asked to pad with " << *padded << ".";
    return RET_ERROR;
  }
  return CheckOutputShape();
}

int AvgPoolFusionDSPKernel::ResolveActBounds() {
  auto *param = reinterpret_cast<PoolingParameter *>(op_parameter_);
  switch (param->act_type_) {
    case ActType_No:
      clip_lower_ = kNoClipLower;
      clip_upper_ = kNoClipUpper;
      break;
    case ActType_Relu:
      clip_lower_ = kClipAtZero;
      clip_upper_ = kNoClipUpper;
      break;
    case ActType_Relu6:
      clip_lower_ = kClipAtZero;
      clip_upper_ = kRelu6UpperBound;
      break;
    default:
      MS_LOG(ERROR) << "AvgPoolFusion cannot express activation type " << param->act_type_ << " as a clip on the mean.";
      return RET_ERROR;
  }
  return RET_OK;
}

int AvgPoolFusionDSPKernel::CheckOutputShape() {
  auto *param = reinterpret_cast<PoolingParameter *>(op_parameter_);
  const auto &out_shape = Output()->shape();
  if (static_cast<int>(out_shape.size()) != kPoolRank) {
    MS_LOG(ERROR) << "AvgPoolFusion output has rank " << out_shape.size() << ", not " << kPoolRank << ".";
    return RET_ERROR;
  }
  if (out_shape[kBatchDim] != batch_ || out_shape[kChannelDim] != channel_) {
    MS_LOG(ERROR) << "AvgPoolFusion keeps batch and channel, got " << out_shape[kBatchDim] << "/"
                  << out_shape[kChannelDim] << " for " << batch_ << "/" << channel_ << ".";
    return RET_ERROR;
  }
  // Both spatial dimensions have to be a count of windows the device can loop over. The identity below does
  // not make sure of that on its own: an output whose spatial pair is still the -1 of an uninferred shape
  // satisfies it exactly whenever the window is two strides wider than the plane, and the creator hands such
  // a kernel back without running CheckSpecs at all.
  if (out_shape[kHeightDim] <= 0 || out_shape[kWidthDim] <= 0) {
    MS_LOG(ERROR) << "AvgPoolFusion output is " << out_shape[kHeightDim] << "x" << out_shape[kWidthDim]
                  << " windows wide, which the device cannot count.";
    return RET_ERROR;
  }
  // Every window has to land inside the input with no part hanging over the end: the DSP averages what
  // it read and divides by that count, while Lite divides by the whole window. Exact tiling is the one
  // shape both agree on, and it says nothing about round_type_ because a tiled pool has no remainder to
  // round.
  const std::array<int, 2> reach = {(out_shape[kHeightDim] - 1) * param->stride_h_ + window_h_,
                                    (out_shape[kWidthDim] - 1) * param->stride_w_ + window_w_};
  const std::array<int, 2> input_spatial = {input_h_, input_w_};
  if (!std::equal(reach.begin(), reach.end(), input_spatial.begin())) {
    MS_LOG(ERROR) << "AvgPoolFusion windows of " << window_h_ << "x" << window_w_ << " stepping by " << param->stride_h_
                  << "x" << param->stride_w_ << " over " << input_h_ << "x" << input_w_
                  << " do not tile it exactly; the output reaches " << reach[0] << "x" << reach[1] << ".";
    return RET_ERROR;
  }
  output_h_ = out_shape[kHeightDim];
  output_w_ = out_shape[kWidthDim];
  return RET_OK;
}

int AvgPoolFusionDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "AvgPoolFusion DSP allocator is null.";
    return RET_ERROR;
  }
  // A graph whose output shape was unknown at creation never reached CheckSpecs, and a resized graph may
  // skip Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<PoolingParameter *>(op_parameter_);
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(Input()->data());
  if (in_device_ptr == 0) {
    MS_LOG(ERROR) << "AvgPoolFusion input device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(Output()->data());
  if (out_device_ptr == 0) {
    MS_LOG(ERROR) << "AvgPoolFusion output device ptr is null.";
    return RET_ERROR;
  }
  int ret = avg_pool_fusion_func(in_device_ptr, out_device_ptr, batch_, input_h_, input_w_, channel_, window_h_,
                                 window_w_, output_h_, output_w_, param->stride_h_, param->stride_w_, param->pad_u_,
                                 param->pad_l_, clip_lower_, clip_upper_, static_cast<unsigned int>(core_mask_),
                                 static_cast<int>(Input()->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "AvgPoolFusion run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_AvgPoolFusion, DSPKernelCreator<AvgPoolFusionDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_AvgPoolFusion, DSPKernelCreator<AvgPoolFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
