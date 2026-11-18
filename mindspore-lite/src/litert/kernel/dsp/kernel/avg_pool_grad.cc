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

#include "src/litert/kernel/dsp/kernel/avg_pool_grad.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/pooling_parameter.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_AvgPoolGrad;

namespace mindspore::kernel {

namespace {
constexpr size_t kForwardInputIdx = 0;
constexpr size_t kForwardOutputIdx = 1;
constexpr size_t kGradientIdx = 2;
constexpr size_t kInputGradIdx = 0;
// Both the forward pooling and its gradient work on [batch, height, width, channel].
constexpr int kPoolRank = 4;
// A dimension the graph has not worked out yet is left at -1 rather than guessed at.
constexpr int kUnsetExtent = -1;
constexpr size_t kBatchDim = 0;
constexpr size_t kHeightDim = 1;
constexpr size_t kWidthDim = 2;
constexpr size_t kChannelDim = 3;
constexpr int kNoPad = 0;
}  // namespace

const lite::Tensor *AvgPoolGradDSPKernel::ForwardInput() const {
  return in_tensors_.size() > kForwardInputIdx ? in_tensors_[kForwardInputIdx] : nullptr;
}

const lite::Tensor *AvgPoolGradDSPKernel::ForwardOutput() const {
  return in_tensors_.size() > kForwardOutputIdx ? in_tensors_[kForwardOutputIdx] : nullptr;
}

const lite::Tensor *AvgPoolGradDSPKernel::Gradient() const {
  return in_tensors_.size() > kGradientIdx ? in_tensors_[kGradientIdx] : nullptr;
}

const lite::Tensor *AvgPoolGradDSPKernel::InputGrad() const {
  return out_tensors_.size() > kInputGradIdx ? out_tensors_[kInputGradIdx] : nullptr;
}

int AvgPoolGradDSPKernel::Prepare() {
  // A graph that was still guessing its shapes hands the kernel over without running CheckSpecs, because the
  // creator returns early the moment an output dimension still says -1, and the framework prepares kernels at
  // that point. There is no geometry to settle out of a shape that has not arrived, so the settling is left to
  // CheckSpecs and to Run, which resolves the same geometry again once the shapes are there.
  if (!ShapesAreSettled()) {
    return RET_OK;
  }
  return ResolveGeometry();
}

bool AvgPoolGradDSPKernel::ShapesAreSettled() const {
  const std::vector<const lite::Tensor *> tensors = {ForwardInput(), ForwardOutput(), Gradient(), InputGrad()};
  for (const auto *tensor : tensors) {
    if (tensor == nullptr) {
      continue;
    }
    const auto &shape = tensor->shape();
    if (std::find(shape.begin(), shape.end(), kUnsetExtent) != shape.end()) {
      return false;
    }
  }
  return true;
}

int AvgPoolGradDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int AvgPoolGradDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "AvgPoolGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < INPUT_TENSOR_SIZE_3) {
    MS_LOG(ERROR) << "AvgPoolGrad needs the forward input, the forward output and the gradient, got "
                  << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "AvgPoolGrad expects 1 output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < INPUT_TENSOR_SIZE_3; ++i) {
    if (in_tensors_[i] == nullptr) {
      MS_LOG(ERROR) << "AvgPoolGrad input " << i << " is null.";
      return RET_ERROR;
    }
  }
  auto *input_grad = InputGrad();
  if (input_grad == nullptr) {
    MS_LOG(ERROR) << "AvgPoolGrad output tensor is null.";
    return RET_ERROR;
  }
  // The forward output contributes nothing but the places its windows sat, so it is a NHWC tensor like the
  // other two. Checking its rank here rather than where it is compared keeps a graph that dropped a dimension
  // from being waved through by that comparison deciding the two are simply not comparable.
  if (static_cast<int>(ForwardInput()->shape().size()) != kPoolRank ||
      static_cast<int>(ForwardOutput()->shape().size()) != kPoolRank ||
      static_cast<int>(Gradient()->shape().size()) != kPoolRank) {
    MS_LOG(ERROR) << "AvgPoolGrad expects NHWC tensors, the forward input has rank " << ForwardInput()->shape().size()
                  << ", the forward output has rank " << ForwardOutput()->shape().size()
                  << " and the gradient has rank " << Gradient()->shape().size() << ".";
    return RET_ERROR;
  }
  // The forward output only contributes its shape, so it is the gradient, the input and their gradient
  // that have to share one dtype for the device to read them as one kind of number.
  const auto data_type = Gradient()->data_type();
  if (ForwardInput()->data_type() != data_type || input_grad->data_type() != data_type) {
    MS_LOG(ERROR) << "AvgPoolGrad needs one dtype for gradient " << data_type << ", input "
                  << ForwardInput()->data_type() << ", output " << input_grad->data_type() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int AvgPoolGradDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<PoolingParameter *>(op_parameter_);
  const auto &in_shape = ForwardInput()->shape();
  const auto &grad_shape = Gradient()->shape();
  batch_ = in_shape[kBatchDim];
  input_h_ = in_shape[kHeightDim];
  input_w_ = in_shape[kWidthDim];
  channel_ = in_shape[kChannelDim];
  output_h_ = grad_shape[kHeightDim];
  output_w_ = grad_shape[kWidthDim];
  const std::array<int, 6> extents = {batch_, input_h_, input_w_, channel_, output_h_, output_w_};
  const auto bad_extent = std::find_if(extents.begin(), extents.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != extents.end()) {
    MS_LOG(ERROR) << "AvgPoolGrad has an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  if (grad_shape[kChannelDim] != channel_ || grad_shape[kBatchDim] != batch_) {
    MS_LOG(ERROR) << "AvgPoolGrad gradient covers " << grad_shape[kBatchDim] << " batches of "
                  << grad_shape[kChannelDim] << " channels while the input has " << batch_ << " of " << channel_ << ".";
    return RET_ERROR;
  }
  // A global pool spreads over the whole plane, so the window becomes the input itself.
  window_h_ = param->global_ ? input_h_ : param->window_h_;
  window_w_ = param->global_ ? input_w_ : param->window_w_;
  const std::array<int, 4> positives = {window_h_, window_w_, param->stride_h_, param->stride_w_};
  const auto bad_setting = std::find_if(positives.begin(), positives.end(), [](int value) { return value <= 0; });
  if (bad_setting != positives.end()) {
    MS_LOG(ERROR) << "AvgPoolGrad has a window or stride setting of " << *bad_setting << ".";
    return RET_ERROR;
  }
  // Unlike the forward pool, the gradient divides by the whole window and simply stops at the edge of the
  // input, which is what Lite's CPU average gradient does too, cell for cell. A negative pad would make
  // both of them walk off the start of the plane.
  if (param->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "AvgPoolGrad cannot use Pad_same padding, it is derived at runtime.";
    return RET_ERROR;
  }
  const std::array<int, 4> pads = {param->pad_u_, param->pad_d_, param->pad_l_, param->pad_r_};
  const auto bad_pad = std::find_if(pads.begin(), pads.end(), [](int pad) { return pad < kNoPad; });
  if (bad_pad != pads.end()) {
    MS_LOG(ERROR) << "AvgPoolGrad pads with " << *bad_pad << ".";
    return RET_ERROR;
  }
  // The device is told the top and the left padding and nothing else: its twelve packed settings have no slot
  // for the bottom or the right. A graph padded differently along one axis would have been pooled one way and
  // spread back another, with no way to tell the hardware the difference, so it is refused here rather than
  // answered differently from Lite's CPU.
  if (param->pad_u_ != param->pad_d_ || param->pad_l_ != param->pad_r_) {
    MS_LOG(ERROR) << "AvgPoolGrad pads " << param->pad_u_ << " above and " << param->pad_d_ << " below, "
                  << param->pad_l_ << " left and " << param->pad_r_ << " right, which is more than the device "
                  << "can be told.";
    return RET_ERROR;
  }
  return CheckShapes();
}

int AvgPoolGradDSPKernel::CheckShapes() const {
  const auto &out_shape = InputGrad()->shape();
  const auto &grad_shape = Gradient()->shape();
  const auto &forward_shape = ForwardOutput()->shape();
  if (static_cast<int>(out_shape.size()) != kPoolRank) {
    MS_LOG(ERROR) << "AvgPoolGrad input gradient has rank " << out_shape.size() << ", not " << kPoolRank << ".";
    return RET_ERROR;
  }
  // The gradient lands where the forward input was, so the two have to describe the same plane.
  const auto &input_shape = ForwardInput()->shape();
  for (int dim = 0; dim < kPoolRank; ++dim) {
    if (out_shape[dim] != input_shape[dim]) {
      MS_LOG(ERROR) << "AvgPoolGrad output dimension " << dim << " is " << out_shape[dim] << " but the forward input "
                    << "has " << input_shape[dim] << ".";
      return RET_ERROR;
    }
  }
  // The forward output tensor only says where the windows were; it must agree with the gradient. Both are
  // NHWC by the time this runs, so the dimensions line up one to one and there is nothing to skip.
  for (int dim = 0; dim < kPoolRank; ++dim) {
    if (forward_shape[dim] != grad_shape[dim]) {
      MS_LOG(ERROR) << "AvgPoolGrad forward output dimension " << dim << " is " << forward_shape[dim]
                    << " while the gradient has " << grad_shape[dim] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int AvgPoolGradDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "AvgPoolGrad DSP allocator is null.";
    return RET_ERROR;
  }
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<PoolingParameter *>(op_parameter_);
  const uint64_t grad_device_ptr = allocator->GetDeviceMemPtr(Gradient()->data());
  if (grad_device_ptr == 0) {
    MS_LOG(ERROR) << "AvgPoolGrad gradient device ptr is null.";
    return RET_ERROR;
  }
  // The output is written through, so it is taken from the tensor list rather than the read-only view.
  auto *input_grad = out_tensors_[kInputGradIdx];
  const uint64_t input_grad_device_ptr = allocator->GetDeviceMemPtr(input_grad->data());
  if (input_grad_device_ptr == 0) {
    MS_LOG(ERROR) << "AvgPoolGrad input gradient device ptr is null.";
    return RET_ERROR;
  }
  // The device adds into the output rather than writing it, so whatever the buffer held would otherwise
  // count as gradient.
  const size_t output_bytes =
    static_cast<size_t>(input_grad->ElementsNum()) * lite::DataTypeSize(input_grad->data_type());
  std::memset(input_grad->MutableData(), 0, output_bytes);

  // The settings go over in the order the armc entry declares them, and that order is not one order through-
  // out: the output pair runs height then width while the input, stride, pad and window pairs all run width
  // then height. avg_pool_grad_func takes (batch, output_h, output_w, channel, input_w, input_h, stride_w,
  // stride_h, pad_l, pad_u, window_w, window_h, ...) and the twelve slots it packs follow the same shape, so
  // this is the SDK's own convention rather than a slip. It also means the padding the device can be told
  // about is the top and the left: the bottom and the right have no slot to arrive in.
  int ret = avg_pool_grad_func(grad_device_ptr, input_grad_device_ptr, batch_, output_h_, output_w_, channel_, input_w_,
                               input_h_, param->stride_w_, param->stride_h_, param->pad_l_, param->pad_u_, window_w_,
                               window_h_, static_cast<unsigned int>(core_mask_),
                               static_cast<int>(Gradient()->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "AvgPoolGrad run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_AvgPoolGrad, DSPKernelCreator<AvgPoolGradDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_AvgPoolGrad, DSPKernelCreator<AvgPoolGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
