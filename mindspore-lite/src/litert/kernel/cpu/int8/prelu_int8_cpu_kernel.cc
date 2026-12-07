/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/litert/kernel/cpu/int8/prelu_int8_cpu_kernel.h"
#include <cstdlib>
#include <cstring>
#include "include/securec.h"
#include "nnacl_c/int8/prelu_int8.h"
#include "src/litert/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_PReLUFusion;

namespace mindspore::kernel {
namespace {

int PReluInt8Run(void *cdata, int task_id, float, float) {
  if (cdata == nullptr) {
    MS_LOG(ERROR) << "input cdata is nullptr!";
    return RET_ERROR;
  }
  auto prelu = static_cast<PReluInt8CPUKernel *>(cdata);
  auto ret = prelu->DoExecute(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "PReluInt8Run task_id " << task_id << " failed.";
  }
  return ret;
}
}  // namespace

PReluInt8CPUKernel::~PReluInt8CPUKernel() {
  if (slope_data_ != nullptr) {
    free(slope_data_);
    slope_data_ = nullptr;
  }
}

int PReluInt8CPUKernel::InitSlopeData() {
  auto *slope_tensor = in_tensors_.at(kWeightIndex);
  MS_CHECK_TRUE_MSG(slope_tensor->data() != nullptr, RET_ERROR, "Slope tensor data is nullptr.");

  if (slope_data_ != nullptr) {
    free(slope_data_);
    slope_data_ = nullptr;
  }
  slope_data_ = static_cast<float *>(malloc(static_cast<size_t>(slope_size_) * sizeof(float)));
  if (slope_data_ == nullptr) {
    MS_LOG(ERROR) << "Malloc slope_data failed.";
    return RET_MEMORY_FAILED;
  }

  auto slope_raw = static_cast<const float *>(slope_tensor->data());
  auto copy_size = static_cast<size_t>(slope_size_) * sizeof(float);
  auto ret = memcpy_s(slope_data_, copy_size, slope_raw, copy_size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy_s slope data failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

int PReluInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), C2NUM);
  CHECK_LESS_RETURN(out_tensors_.size(), C1NUM);
  CHECK_NULL_RETURN(in_tensors_[kInputIndex]);
  CHECK_NULL_RETURN(in_tensors_[kWeightIndex]);
  CHECK_NULL_RETURN(out_tensors_[kOutputIndex]);

  if (in_tensors_[kInputIndex]->data_type() != mindspore::kNumberTypeInt8 ||
      out_tensors_[kOutputIndex]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "Datatype error, input data_type: " << in_tensors_[kInputIndex]->data_type()
                  << ", output data_type: " << out_tensors_[kOutputIndex]->data_type();
    return RET_ERROR;
  }
  if (in_tensors_[kWeightIndex]->data_type() != mindspore::kNumberTypeFloat32) {
    MS_LOG(ERROR) << "PReLUInt8 slope must be fp32, but got " << in_tensors_[kWeightIndex]->data_type();
    return RET_ERROR;
  }

  prelu_param_ = reinterpret_cast<PReluParameter *>(op_parameter_);
  if (prelu_param_->broadcast_mode_ != PRELU_BROADCAST_SCALAR &&
      prelu_param_->broadcast_mode_ != PRELU_BROADCAST_GENERIC) {
    MS_LOG(ERROR) << "Invalid broadcast_mode_: " << prelu_param_->broadcast_mode_;
    return RET_ERROR;
  }

  auto *input_tensor = in_tensors_.at(kInputIndex);
  auto in_quant_args = input_tensor->quant_params();
  MS_CHECK_TRUE_MSG(!in_quant_args.empty(), RET_ERROR, "Input quant param cannot be empty.");
  quant_prelu_parm_.in_args_.scale_ = static_cast<float>(in_quant_args.front().scale);
  quant_prelu_parm_.in_args_.zp_ = in_quant_args.front().zeroPoint;

  auto *out_tensor = out_tensors_.at(kOutputIndex);
  auto out_quant_args = out_tensor->quant_params();
  MS_CHECK_TRUE_MSG(!out_quant_args.empty(), RET_ERROR, "Output quant param cannot be empty.");
  quant_prelu_parm_.out_args_.scale_ = static_cast<float>(out_quant_args.front().scale);
  quant_prelu_parm_.out_args_.zp_ = out_quant_args.front().zeroPoint;

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int PReluInt8CPUKernel::ReSize() {
  auto *input_tensor = in_tensors_.at(kInputIndex);
  auto *slope_tensor = in_tensors_.at(kWeightIndex);

  if (prelu_param_->broadcast_mode_ == PRELU_BROADCAST_GENERIC &&
      prelu_param_->element_num_ != input_tensor->ElementsNum()) {
    MS_LOG(ERROR) << "element_num mismatch: param " << prelu_param_->element_num_ << " vs input "
                  << input_tensor->ElementsNum();
    return RET_ERROR;
  }

  slope_size_ = slope_tensor->ElementsNum();
  MS_CHECK_GT(slope_size_, 0, RET_ERROR);

  return RET_OK;
}

int PReluInt8CPUKernel::Run() {
  auto ret = InitSlopeData();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init slope data failed.";
    return ret;
  }

  ret = ParallelLaunch(this->ms_context_, PReluInt8Run, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Run PRelu int8 failed, ret: " << ret;
  }
  return ret;
}

int PReluInt8CPUKernel::DoExecute(int task_id) {
  auto input_tensor = in_tensors_.at(kInputIndex);
  auto out_tensor = out_tensors_.at(kOutputIndex);
  int8_t *input_data = static_cast<int8_t *>(input_tensor->data());
  int8_t *output_data = static_cast<int8_t *>(out_tensor->data());

  MS_CHECK_TRUE_MSG(input_data != nullptr, RET_ERROR, "Input data is null.");
  MS_CHECK_TRUE_MSG(output_data != nullptr, RET_ERROR, "Output data is null.");
  MS_CHECK_TRUE_MSG(slope_data_ != nullptr, RET_ERROR, "Slope data is null.");

  int thread_num = prelu_param_->op_parameter_.thread_num_;
  const int element_num = static_cast<int>(input_tensor->ElementsNum());
  if (prelu_param_->broadcast_mode_ == PRELU_BROADCAST_GENERIC) {
    PReluBroadcastInt8(input_data, output_data, &quant_prelu_parm_.in_args_, &quant_prelu_parm_.out_args_, slope_data_,
                       prelu_param_->input_shape_, prelu_param_->slope_shape_, prelu_param_->slope_strides_,
                       prelu_param_->rank_, prelu_param_->element_num_, thread_num, task_id);
  } else if (slope_size_ == 1) {
    // Legacy path: the broadcast descriptor is absent, infer the slope mode from the slope tensor.
    PReluShareChannelInt8(input_data, output_data, &quant_prelu_parm_.in_args_, &quant_prelu_parm_.out_args_,
                          slope_data_[0], element_num, thread_num, task_id);
  } else {
    const int channel = input_tensor->Channel();
    MS_CHECK_TRUE_MSG(channel > 0 && element_num % channel == 0, RET_ERROR, "invalid channel for PRelu int8.");
    PReluPerChannelInt8(input_data, output_data, &quant_prelu_parm_.in_args_, &quant_prelu_parm_.out_args_, slope_data_,
                        element_num / channel, channel, thread_num, task_id);
  }
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_PReLUFusion, LiteKernelCreator<PReluInt8CPUKernel>)
}  // namespace mindspore::kernel
