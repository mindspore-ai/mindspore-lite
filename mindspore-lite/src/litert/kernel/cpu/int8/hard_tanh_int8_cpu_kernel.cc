/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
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

#include "src/litert/lite_kernel.h"
#include "nnacl_c/activation_parameter.h"
#include "src/litert/kernel/cpu/int8/hard_tanh_int8_cpu_kernel.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::ActivationType_HARD_TANH;

namespace mindspore::kernel {
int HardTanhInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), C1NUM);
  CHECK_LESS_RETURN(out_tensors_.size(), C1NUM);
  CHECK_NULL_RETURN(in_tensors_[0]);
  CHECK_NULL_RETURN(out_tensors_[0]);
  if (in_tensors_[0]->data_type() != mindspore::kNumberTypeInt8 ||
      out_tensors_[0]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "Datatype error, input0 data_type is " << in_tensors_[0]->data_type() << ", output data_type is "
                  << out_tensors_[0]->data_type();
    return RET_ERROR;
  }
  lite::Tensor *input = in_tensors_.at(0);
  lite::Tensor *output = out_tensors_.at(0);
  const auto &input1_params = input->quant_params();
  const auto &output_params = output->quant_params();
  MS_CHECK_TRUE_MSG(!input1_params.empty(), RET_ERROR, "Input quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!output_params.empty(), RET_ERROR, "Output quant param cannot be empty.");

  hard_tanh_quant_.in_scale_ = input1_params.front().scale;
  hard_tanh_quant_.in_zp_ = input1_params.front().zeroPoint;
  hard_tanh_quant_.out_scale_ = output_params.front().scale;
  hard_tanh_quant_.out_zp_ = output_params.front().zeroPoint;

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int HardTanhInt8CPUKernel::ReSize() {
  element_size_ = in_tensors_.at(0)->ElementsNum();
  thread_count_ = MSMIN(element_size_, op_parameter_->thread_num_);
  if (thread_count_ <= 0) {
    thread_stride_ = 0;
    return RET_OK;
  }
  thread_stride_ = UP_DIV(element_size_, thread_count_);
  return RET_OK;
}

int HardTanhInt8CPUKernel::DoActivation(int taskId) const {
  auto clip_parameter = reinterpret_cast<ActivationParameter *>(op_parameter_);
  MSLITE_CHECK_PTR(clip_parameter);
  CHECK_LESS_RETURN(in_tensors_.size(), kInputIndex + 1);
  CHECK_LESS_RETURN(out_tensors_.size(), kOutputIndex + 1);
  int8_t *input_data = reinterpret_cast<int8_t *>(in_tensors_.at(kInputIndex)->data());
  int8_t *output_data = reinterpret_cast<int8_t *>(out_tensors_.at(kOutputIndex)->data());
  MSLITE_CHECK_PTR(input_data);
  MSLITE_CHECK_PTR(output_data);

  int32_t current_size = element_size_ - taskId * thread_stride_;
  current_size = MSMIN(thread_stride_, current_size);
  if (current_size <= 0) {
    return RET_OK;
  }

  HardTanhQuantInt8(input_data + taskId * thread_stride_, output_data + taskId * thread_stride_, current_size,
                    clip_parameter->min_val_, clip_parameter->max_val_, &hard_tanh_quant_);
  return RET_OK;
}

int HardTanhInt8Run(void *cdata, int taskId, float, float) {
  auto activationKernel = reinterpret_cast<HardTanhInt8CPUKernel *>(cdata);
  auto ret = activationKernel->DoActivation(taskId);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "HardTanhInt8Run error taskId[" << taskId << "] ret[" << ret << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int HardTanhInt8CPUKernel::Run() {
  auto ret = ParallelLaunch(this->ms_context_, HardTanhInt8Run, this, thread_count_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "HardTanhInt8 Run failed";
    return ret;
  }
  return RET_OK;
}
}  // namespace mindspore::kernel
