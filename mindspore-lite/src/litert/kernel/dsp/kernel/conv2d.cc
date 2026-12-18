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

#include "src/litert/kernel/dsp/kernel/conv2d.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Conv2DFusion;

namespace mindspore::kernel {

constexpr int kInputIdx = 0;
constexpr int kWeightIdx = 1;
constexpr int kBiasIdx = 2;
constexpr int kOutIdx = 0;
constexpr int kConvWeightDim = 4;
constexpr int kWeightChannelIdx = 3;

namespace {
int CheckConv2dTensors(const std::vector<lite::Tensor *> &in, const std::vector<lite::Tensor *> &out) {
  if (in.size() != INPUT_TENSOR_SIZE_2 && in.size() != INPUT_TENSOR_SIZE_3) {
    MS_LOG(ERROR) << "conv2d kernel input size invalid: in=" << in.size();
    return RET_ERROR;
  }
  if (out.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "conv2d kernel output size invalid: out=" << out.size();
    return RET_ERROR;
  }
  if (in[kInputIdx] == nullptr || in[kWeightIdx] == nullptr || out[kOutIdx] == nullptr ||
      (in.size() == INPUT_TENSOR_SIZE_3 && in[kBiasIdx] == nullptr)) {
    MS_LOG(ERROR) << "conv2d input/weight/output/bias tensor is null.";
    return RET_ERROR;
  }
  const auto valid_shape = [](const std::vector<int> &shape) {
    return shape.size() == kConvWeightDim && std::all_of(shape.begin(), shape.end(), [](int dim) { return dim > 0; });
  };
  if (!valid_shape(in[kInputIdx]->shape()) || !valid_shape(in[kWeightIdx]->shape()) ||
      !valid_shape(out[kOutIdx]->shape())) {
    MS_LOG(ERROR) << "conv2d input, weight and output must be 4D with positive dimensions.";
    return RET_ERROR;
  }
  return RET_OK;
}

int CheckConv2dDtypes(const std::vector<lite::Tensor *> &in, const std::vector<lite::Tensor *> &out) {
  // conv2d_func builds one kernel name from a single dtype, so all data tensors
  // must share the input dtype. Reject mixed-dtype cases here to let the
  // scheduler fall back to CPU instead of launching a wrong DSP kernel.
  const auto dtype = in[kInputIdx]->data_type();
  if (dtype != kNumberTypeFloat32 && dtype != kNumberTypeFloat16) {
    MS_LOG(ERROR) << "conv2d unsupported input dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  if (in[kWeightIdx]->data_type() != dtype || out[kOutIdx]->data_type() != dtype) {
    MS_LOG(ERROR) << "conv2d weight/output dtype mismatch with input.";
    return RET_ERROR;
  }
  if (in.size() == INPUT_TENSOR_SIZE_3 && in[kBiasIdx]->data_type() != dtype) {
    MS_LOG(ERROR) << "conv2d bias dtype mismatch with input.";
    return RET_ERROR;
  }
  return RET_OK;
}

int CheckConv2dAttributes(const std::vector<lite::Tensor *> &in, const std::vector<lite::Tensor *> &out,
                          const ConvParameter *param) {
  // conv2d_func takes one pad per dimension and computes output size with
  // symmetric padding (pad*2). Asymmetric or runtime-derived (SAME) padding
  // would be computed incorrectly and may overflow the output buffer, so
  // reject these cases and let the scheduler fall back to CPU.
  if (param->pad_u_ != param->pad_d_ || param->pad_l_ != param->pad_r_) {
    MS_LOG(ERROR) << "conv2d only supports symmetric padding.";
    return RET_ERROR;
  }
  if (param->pad_mode_ == Pad_same) {
    MS_LOG(ERROR) << "conv2d does not support Pad_same mode (padding derived at runtime).";
    return RET_ERROR;
  }
  // conv2d_func reads in_channel/group and expects weight[3] == in_channel/group.
  // Reject inconsistent group shapes here so the scheduler falls back to CPU
  // instead of launching a DSP kernel with wrong shapes.
  const int group = param->group_;
  const int in_channel = in[kInputIdx]->Channel();
  const int out_channel = out[kOutIdx]->Channel();
  const auto &weight_shape = in[kWeightIdx]->shape();
  if (group <= 0 || in_channel <= 0 || out_channel <= 0 || in_channel % group != 0 || out_channel % group != 0 ||
      weight_shape[kWeightChannelIdx] != in_channel / group) {
    MS_LOG(ERROR) << "conv2d invalid group=" << group << " in_channel=" << in_channel << " out_channel=" << out_channel;
    return RET_ERROR;
  }
  if (in.size() == INPUT_TENSOR_SIZE_3 && in[kBiasIdx]->ElementsNum() != static_cast<int64_t>(out_channel)) {
    MS_LOG(ERROR) << "conv2d bias has " << in[kBiasIdx]->ElementsNum() << " elements while the output needs "
                  << out_channel << ".";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int Conv2dDSPKernel::CheckSpecs() {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "conv2d kernel parameter is null.";
    return RET_ERROR;
  }
  if (CheckConv2dTensors(in_tensors_, out_tensors_) != RET_OK) {
    return RET_ERROR;
  }
  if (CheckConv2dDtypes(in_tensors_, out_tensors_) != RET_OK) {
    return RET_ERROR;
  }
  return CheckConv2dAttributes(in_tensors_, out_tensors_, param_);
}

int Conv2dDSPKernel::Prepare() {
  param_ = reinterpret_cast<ConvParameter *>(op_parameter_);
  return CheckSpecs();
}

int Conv2dDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *weight = in_tensors_[kWeightIdx];
  auto *output = out_tensors_[kOutIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Conv2dDSPKernel allocator is null.";
    return RET_ERROR;
  }
  uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  uint64_t weight_ptr = allocator->GetDeviceMemPtr(weight->data());
  uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || weight_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "Conv2dDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  // Bias is optional: a 3rd input tensor carries it, otherwise pass a null device pointer.
  uint64_t bias_ptr = 0;
  if (in_tensors_.size() == INPUT_TENSOR_SIZE_3) {
    bias_ptr = allocator->GetDeviceMemPtr(in_tensors_[kBiasIdx]->data());
    if (bias_ptr == 0) {
      MS_LOG(ERROR) << "Conv2dDSPKernel bias device ptr is null.";
      return RET_ERROR;
    }
  }

  const int batch = input->Batch();
  const int input_h = input->Height();
  const int input_w = input->Width();
  const int in_channel = input->Channel();
  const int out_channel = output->Channel();
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());

  int ret =
    conv2d_func(in_ptr, weight_ptr, bias_ptr, out_ptr, batch, input_h, input_w, in_channel, out_channel,
                param_->kernel_h_, param_->kernel_w_, param_->stride_h_, param_->stride_w_, param_->pad_u_,
                param_->pad_l_, param_->dilation_h_, param_->dilation_w_, param_->group_, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Conv2dDSPKernel run failed, dtype=" << dtype;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Conv2DFusion, DSPKernelCreator<Conv2dDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Conv2DFusion, DSPKernelCreator<Conv2dDSPKernel>)
#endif
}  // namespace mindspore::kernel
