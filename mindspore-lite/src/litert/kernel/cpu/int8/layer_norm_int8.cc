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
#include "src/litert/kernel/cpu/int8/layer_norm_int8.h"
#include "src/litert/allocator_dispatch.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LayerNormFusion;

namespace mindspore::kernel {
namespace {
constexpr int min_layernorm_input = 3;
constexpr int min_layernorm_output = 1;
}  // namespace
LayerNormInt8CPUKernel::~LayerNormInt8CPUKernel() {
  if (compute_ != nullptr) {
    MSLiteFree(compute_);
    compute_ = nullptr;
  }
  if (quant_param_ != nullptr) {
    MSLiteFree(quant_param_);
    quant_param_ = nullptr;
  }
  if (gamma_ptr_ != nullptr) {
    MSLiteFree(gamma_ptr_);
    gamma_ptr_ = nullptr;
  }
  if (beta_ptr_ != nullptr) {
    MSLiteFree(beta_ptr_);
    beta_ptr_ = nullptr;
  }
}

int LayerNormInt8CPUKernel::CalStaticInput() {
  CHECK_LESS_RETURN(in_tensors_.size(), min_layernorm_input);
  CHECK_LESS_RETURN(out_tensors_.size(), min_layernorm_output);
  lite::Tensor *gamma_tensor = in_tensors_.at(Index1);
  CHECK_NULL_RETURN(gamma_tensor);
  lite::Tensor *beta_tensor = in_tensors_.at(Index2);
  CHECK_NULL_RETURN(beta_tensor);
  MS_CHECK_GT(gamma_tensor->ElementsNum(), 0, RET_ERROR);
  MS_CHECK_TRUE_RET(!SIZE_MUL_OVERFLOW(gamma_tensor->ElementsNum(), sizeof(float)), RET_ERROR);
  gamma_ptr_ = reinterpret_cast<float *>(MSLiteMalloc(gamma_tensor->ElementsNum() * sizeof(float)));
  CHECK_NULL_RETURN(gamma_ptr_);
  int8_t *src_gamma = reinterpret_cast<int8_t *>(gamma_tensor->data());
  for (int i = 0; i < gamma_tensor->ElementsNum(); i++) {
    gamma_ptr_[i] = (src_gamma[i] - quant_param_->gamma_zp_) * quant_param_->gamma_scale_;
  }

  MS_CHECK_GT(beta_tensor->ElementsNum(), 0, RET_ERROR);
  MS_CHECK_TRUE_RET(!SIZE_MUL_OVERFLOW(beta_tensor->ElementsNum(), sizeof(float)), RET_ERROR);
  beta_ptr_ = reinterpret_cast<float *>(MSLiteMalloc(beta_tensor->ElementsNum() * sizeof(float)));
  if (beta_ptr_ == nullptr) {
    MS_LOG(ERROR) << "malloc beta_ptr_ failed";
    MSLiteFree(gamma_ptr_);
    gamma_ptr_ = nullptr;
    return RET_ERROR;
  }
  for (int i = 0; i < beta_tensor->ElementsNum(); i++) {
    if (beta_tensor->data_type() == kNumberTypeInt8) {
      int8_t val = reinterpret_cast<int8_t *>(beta_tensor->data())[i];
      beta_ptr_[i] = (val - quant_param_->beta_zp_) * quant_param_->beta_scale_;
    } else if (beta_tensor->data_type() == kNumberTypeInt32) {
      int32_t val = reinterpret_cast<int32_t *>(beta_tensor->data())[i];
      beta_ptr_[i] = (val - quant_param_->beta_zp_) * quant_param_->beta_scale_;
    }
  }
  return RET_OK;
}

int LayerNormInt8CPUKernel::SetQuantArgs() {
  CHECK_LESS_RETURN(in_tensors_.size(), min_layernorm_input);
  CHECK_LESS_RETURN(out_tensors_.size(), min_layernorm_output);
  lite::Tensor *input = in_tensors_.at(0);
  CHECK_NULL_RETURN(input);
  lite::Tensor *gamma_tensor = in_tensors_.at(Index1);
  CHECK_NULL_RETURN(gamma_tensor);
  lite::Tensor *beta_tensor = in_tensors_.at(Index2);
  CHECK_NULL_RETURN(beta_tensor);
  lite::Tensor *output = out_tensors_.at(0);
  CHECK_NULL_RETURN(output);

  const auto &input_params = input->quant_params();
  const auto &gamma_params = gamma_tensor->quant_params();
  const auto &beta_params = beta_tensor->quant_params();
  const auto &output_params = output->quant_params();
  MS_CHECK_TRUE_MSG(!input_params.empty(), RET_ERROR, "Input quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!gamma_params.empty(), RET_ERROR, "Gamma quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!beta_params.empty(), RET_ERROR, "Beta quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!output_params.empty(), RET_ERROR, "Output quant param cannot be empty.");
  compute_ = reinterpret_cast<LayerNormComputeParam *>(MSLiteMalloc(sizeof(LayerNormComputeParam)));
  if (compute_ == nullptr) {
    MS_LOG(ERROR) << "Malloc LayerNormComputeParam for LayerNorm int8 op failed!";
    return RET_ERROR;
  }
  compute_->epsilon_ = param_->epsilon_;
  compute_->elementwise_affine_ = param_->elementwise_affine_;
  compute_->begin_norm_axis_ = param_->begin_norm_axis_;
  compute_->begin_params_axis_ = param_->begin_params_axis_;

  quant_param_ = reinterpret_cast<LayerNormQuantArg *>(MSLiteMalloc(sizeof(LayerNormQuantArg)));
  if (quant_param_ == nullptr) {
    MS_LOG(ERROR) << "Malloc LayerNormQuantArg for LayerNorm int8 op failed!";
    return RET_ERROR;
  }
  quant_param_->in_zp_ = input_params.front().zeroPoint;
  quant_param_->in_scale_ = input_params.front().scale;

  quant_param_->out_zp_ = output_params.front().zeroPoint;
  quant_param_->out_scale_ = output_params.front().scale;

  quant_param_->gamma_zp_ = gamma_params.front().zeroPoint;
  quant_param_->gamma_scale_ = gamma_params.front().scale;

  quant_param_->beta_zp_ = beta_params.front().zeroPoint;
  quant_param_->beta_scale_ = beta_params.front().scale;

  if (is_static_input_) {
    return CalStaticInput();
  }
  MS_CHECK_GT(gamma_tensor->ElementsNum(), 0, RET_ERROR);
  MS_CHECK_TRUE_RET(!SIZE_MUL_OVERFLOW(gamma_tensor->ElementsNum(), sizeof(float)), RET_ERROR);
  gamma_ptr_ = reinterpret_cast<float *>(MSLiteMalloc(gamma_tensor->ElementsNum() * sizeof(float)));
  CHECK_NULL_RETURN(gamma_ptr_);
  int8_t *src_gamma = reinterpret_cast<int8_t *>(gamma_tensor->data());
  for (int i = 0; i < gamma_tensor->ElementsNum(); i++) {
    gamma_ptr_[i] = (src_gamma[i] - quant_param_->gamma_zp_) * quant_param_->gamma_scale_;
  }
  MS_CHECK_GT(beta_tensor->ElementsNum(), 0, RET_ERROR);
  MS_CHECK_TRUE_RET(!SIZE_MUL_OVERFLOW(beta_tensor->ElementsNum(), sizeof(float)), RET_ERROR);
  beta_ptr_ = reinterpret_cast<float *>(MSLiteMalloc(beta_tensor->ElementsNum() * sizeof(float)));
  if (beta_ptr_ == nullptr) {
    MS_LOG(ERROR) << "malloc beta_ptr_ failed";
    MSLiteFree(gamma_ptr_);
    gamma_ptr_ = nullptr;
    return RET_ERROR;
  }
  int32_t *src_beta = reinterpret_cast<int32_t *>(beta_tensor->data());
  for (int i = 0; i < beta_tensor->ElementsNum(); i++) {
    beta_ptr_[i] = src_beta[i] * quant_param_->in_scale_ * quant_param_->gamma_scale_;
  }
  return RET_OK;
}

int LayerNormInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), min_layernorm_input);
  CHECK_LESS_RETURN(out_tensors_.size(), min_layernorm_output);
  CHECK_NULL_RETURN(in_tensors_[0]);
  CHECK_NULL_RETURN(in_tensors_[C1NUM]);
  CHECK_NULL_RETURN(in_tensors_[C2NUM]);
  CHECK_NULL_RETURN(out_tensors_[0]);
  if (in_tensors_[0]->data_type() != mindspore::kNumberTypeInt8 ||
      in_tensors_[C1NUM]->data_type() != mindspore::kNumberTypeInt8 ||
      (in_tensors_[C2NUM]->data_type() != mindspore::kNumberTypeInt32 &&
       in_tensors_[C2NUM]->data_type() != mindspore::kNumberTypeInt8) ||
      out_tensors_[0]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "Datatype error, input0 data_type is " << in_tensors_[0]->data_type() << ", input1 data_type is "
                  << in_tensors_[C1NUM]->data_type() << ", input2 data_type is " << in_tensors_[C2NUM]->data_type()
                  << ", output data_type is " << out_tensors_[0]->data_type();
    return RET_ERROR;
  }
  CHECK_NULL_RETURN(param_);
  if (in_tensors_[C1NUM]->IsConst() && in_tensors_[C2NUM]->IsConst()) {
    is_static_input_ = true;
  } else {
    is_static_input_ = false;
    gamma_ptr_ = nullptr;
    beta_ptr_ = nullptr;
  }

  auto ret = SetQuantArgs();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Set QuantArgs failed.";
    return ret;
  }

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int LayerNormInt8CPUKernel::ReSize() {
  auto shape = in_tensors_.front()->shape();
  compute_->begin_norm_axis_ =
    compute_->begin_norm_axis_ > 0 ? compute_->begin_norm_axis_ : compute_->begin_norm_axis_ + shape.size();
  compute_->begin_params_axis_ =
    compute_->begin_params_axis_ > 0 ? compute_->begin_params_axis_ : compute_->begin_params_axis_ + shape.size();

  compute_->norm_outer_size_ = 1;
  for (int i = 0; i < compute_->begin_norm_axis_; ++i) {
    compute_->norm_outer_size_ *= shape.at(i);
  }
  compute_->norm_inner_size_ = 1;
  for (size_t i = compute_->begin_norm_axis_; i < shape.size(); ++i) {
    compute_->norm_inner_size_ *= shape.at(i);
  }
  compute_->params_outer_size_ = 1;
  for (int i = 0; i < compute_->begin_params_axis_; ++i) {
    compute_->params_outer_size_ *= shape.at(i);
  }
  compute_->params_inner_size_ = 1;
  for (size_t i = compute_->begin_params_axis_; i < shape.size(); ++i) {
    compute_->params_inner_size_ *= shape.at(i);
  }
  param_->op_parameter_.thread_num_ = MSMIN(compute_->norm_outer_size_, op_parameter_->thread_num_);
  return RET_OK;
}

int LayerNormInt8CPUKernel::DoExecute(int task_id) {
  int ret;
  if (is_static_input_) {
    ret = LayerNormInt8(src_ptr_, gamma_ptr_, beta_ptr_, dst_ptr_, compute_, quant_param_, task_id,
                        param_->op_parameter_.thread_num_);
  } else {
    CHECK_LESS_RETURN(in_tensors_.size(), THREE_TENSOR);
    auto gamma_int8_ptr_ = reinterpret_cast<int8_t *>(in_tensors_.at(C1NUM)->MutableData());
    CHECK_NULL_RETURN(gamma_int8_ptr_);
    auto beta_int8_ptr_ = reinterpret_cast<int8_t *>(in_tensors_.at(C2NUM)->MutableData());
    CHECK_NULL_RETURN(beta_int8_ptr_);
    ret = LayerNormDynamicInt8(src_ptr_, gamma_int8_ptr_, beta_int8_ptr_, dst_ptr_, compute_, quant_param_, task_id,
                               param_->op_parameter_.thread_num_);
  }
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "DoExecute task id " << task_id << " failed.";
    return ret;
  }
  return RET_OK;
}

int LayerNormInt8Run(void *cdata, int task_id, float, float) {
  auto kernel = reinterpret_cast<LayerNormInt8CPUKernel *>(cdata);
  CHECK_NULL_RETURN(kernel);
  auto ret = kernel->DoExecute(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "LayerNormInt8Run task_id " << task_id << " failed.";
    return ret;
  }
  return RET_OK;
}

int LayerNormInt8CPUKernel::Run() {
  CHECK_LESS_RETURN(in_tensors_.size(), ONE_TENSOR);
  CHECK_LESS_RETURN(out_tensors_.size(), ONE_TENSOR);
  src_ptr_ = reinterpret_cast<int8_t *>(in_tensors_.at(0)->data());
  CHECK_NULL_RETURN(src_ptr_);
  dst_ptr_ = reinterpret_cast<int8_t *>(out_tensors_.at(0)->data());
  CHECK_NULL_RETURN(dst_ptr_);

  auto ret = ParallelLaunch(this->ms_context_, LayerNormInt8Run, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "LayerNormInt8Run error error_code[" << ret << "]";
    return ret;
  }
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_LayerNormFusion, LiteKernelCreator<LayerNormInt8CPUKernel>)
}  // namespace mindspore::kernel
