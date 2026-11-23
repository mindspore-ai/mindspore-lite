/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/int8/batchnorm_int8_coder.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_BatchNorm;
using mindspore::schema::PrimitiveType_FusedBatchNorm;

namespace mindspore::lite::micro::nnacl {
int BatchNormInt8Coder::Prepare(CoderContext *const context) {
  batchnorm_param_ = reinterpret_cast<BatchNormParameter *>(parameter_);
  CHECK_NULL_RETURN(batchnorm_param_);
  CHECK_LESS_RETURN(input_tensors_.size(), C3NUM);
  CHECK_LESS_RETURN(output_tensors_.size(), C1NUM);
  std::vector<int> input_shapes = input_tensor_->shape();
  size_t n_dim = input_shapes.size();
  channel_ = input_shapes[n_dim - 1];
  units_ = 1;
  for (size_t i = 0; i < n_dim - 1; i++) {
    units_ *= input_shapes[i];
  }
  batchnorm_param_->op_parameter_.thread_num_ = MSMIN(batchnorm_param_->op_parameter_.thread_num_, channel_);
  if (target_ == kCortex_M) {
    unit_ = units_;
  } else {
    unit_ = UP_DIV(units_, batchnorm_param_->op_parameter_.thread_num_);
  }
  return SetQuantArgs();
}

int BatchNormInt8Coder::DoCode(CoderContext *context) {
  NNaclInt8Serializer code;
  if (parameter_->type_ == PrimType_FusedBatchNorm) {
    CHECK_LESS_RETURN(input_tensors_.size(), DIMENSION_5D);
    if (input_tensors_.at(C1NUM)->IsConst() && input_tensors_.at(C2NUM)->IsConst() &&
        input_tensors_.at(C3NUM)->IsConst() && input_tensors_.at(C4NUM)->IsConst()) {
      MS_CHECK_RET_CODE(InitFusedConstTensor(), "InitFusedConstTensor failed");
      MS_CHECK_PTR(alpha_addr_);
      MS_CHECK_PTR(beta_addr_);
      code.CodeFunction("BatchNormInt8", output_tensor_, input_tensor_, alpha_addr_, beta_addr_, kDefaultTaskId, unit_,
                        units_, channel_);
    } else {
      code.CodeStruct("quant_param", quant_param_);
      MS_CHECK_TRUE(input_tensors_.size() >= DIMENSION_5D, "input tensors number not match");
      Tensor *scale = input_tensors_.at(1);
      Tensor *offset = input_tensors_.at(kTwo);
      Tensor *mean = input_tensors_.at(kThree);
      Tensor *variance = input_tensors_.at(kFour);
      MS_CHECK_PTR(scale);
      MS_CHECK_PTR(offset);
      MS_CHECK_PTR(mean);
      MS_CHECK_PTR(variance);
      auto eps = batchnorm_param_->epsilon_;
      code.CodeFunction("BatchNormDynamicInt8", output_tensor_, input_tensor_, scale, offset, mean, variance,
                        "&quant_param", eps, kDefaultTaskId, unit_, units_, channel_);
    }
  } else {
    MS_CHECK_RET_CODE(InitConstTensor(), "InitConstTensor failed");
    code.CodeFunction("BatchNormInt8", output_tensor_, input_tensor_, alpha_addr_, beta_addr_, kDefaultTaskId, unit_,
                      units_, channel_);
  }

  Collect(context,
          {
            "nnacl_c/int8/batchnorm_int8.h",
          },
          {
            "batchnorm_int8.c",
          });
  context->AppendCode(code.str());

  return RET_OK;
}

int BatchNormInt8Coder::SetQuantArgs() {
  CHECK_LESS_RETURN(input_tensors_.size(), DIMENSION_3D);
  auto input = input_tensors_.at(Index0);
  auto scale = input_tensors_.at(Index1);
  auto offset = input_tensors_.at(Index2);
  auto output = output_tensors_.at(0);

  CHECK_LESS_RETURN(input->quant_params().size(), 1);
  CHECK_LESS_RETURN(scale->quant_params().size(), 1);
  CHECK_LESS_RETURN(offset->quant_params().size(), 1);
  CHECK_LESS_RETURN(output->quant_params().size(), 1);
  quant_param_.in_.zp_ = input->quant_params().at(0).zeroPoint;
  quant_param_.scale_.zp_ = scale->quant_params().at(0).zeroPoint;
  quant_param_.bias_.zp_ = offset->quant_params().at(0).zeroPoint;
  quant_param_.out_.zp_ = output->quant_params().at(0).zeroPoint;
  quant_param_.in_.scale_ = static_cast<float>(input->quant_params().at(0).scale);
  quant_param_.scale_.scale_ = static_cast<float>(scale->quant_params().at(0).scale);
  quant_param_.bias_.scale_ = static_cast<float>(offset->quant_params().at(0).scale);
  quant_param_.out_.scale_ = static_cast<float>(output->quant_params().at(0).scale);

  if (parameter_->type_ == PrimitiveType_FusedBatchNorm) {
    CHECK_LESS_RETURN(input_tensors_.size(), DIMENSION_5D);
    CHECK_NULL_RETURN(input_tensors_.at(Index3));
    auto mean = input_tensors_.at(Index3);
    CHECK_NULL_RETURN(input_tensors_.at(Index4));
    auto variance = input_tensors_.at(Index4);
    CHECK_LESS_RETURN(mean->quant_params().size(), 1);
    CHECK_LESS_RETURN(variance->quant_params().size(), 1);
    quant_param_.mean_.zp_ = mean->quant_params().at(0).zeroPoint;
    quant_param_.var_.zp_ = variance->quant_params().at(0).zeroPoint;
    quant_param_.mean_.scale_ = static_cast<float>(mean->quant_params().at(0).scale);
    quant_param_.var_.scale_ = static_cast<float>(variance->quant_params().at(0).scale);
  }
  return RET_OK;
}

int BatchNormInt8Coder::InitConstTensor() {
  CHECK_NULL_RETURN(batchnorm_param_);
  MS_CHECK_TRUE(input_tensors_.size() >= kInputSize2, "input tensors number not match");
  Tensor *input = input_tensor_;
  Tensor *mean = input_tensors_.at(1);
  Tensor *variance = input_tensors_.at(kTwo);
  Tensor *output = output_tensor_;

  auto mean_ptr = reinterpret_cast<int8_t *>(mean->MutableData());
  auto var_ptr = reinterpret_cast<int8_t *>(variance->MutableData());

  MS_CHECK_PTR(mean_ptr);
  MS_CHECK_PTR(var_ptr);

  alpha_addr_ = reinterpret_cast<float *>(
    allocator_->Malloc(kNumberTypeFloat, mean->ElementsNum() * sizeof(float), kOfflinePackWeight));
  MS_CHECK_PTR(alpha_addr_);
  beta_addr_ = reinterpret_cast<float *>(
    allocator_->Malloc(kNumberTypeFloat, variance->ElementsNum() * sizeof(float), kOfflinePackWeight));
  MS_CHECK_PTR(beta_addr_);
  auto eps = batchnorm_param_->epsilon_;
  int32_t zp_in = input->quant_params().at(0).zeroPoint;
  int32_t zp_mean = mean->quant_params().at(0).zeroPoint;
  int32_t zp_var = variance->quant_params().at(0).zeroPoint;
  int32_t zp_out = output->quant_params().at(0).zeroPoint;
  auto s_in = static_cast<float>(input->quant_params().at(0).scale);
  auto s_mean = static_cast<float>(mean->quant_params().at(0).scale);
  auto s_var = static_cast<float>(variance->quant_params().at(0).scale);
  auto s_out = static_cast<float>(output->quant_params().at(0).scale);

  for (int i = 0; i < channel_; ++i) {
    float tmp = s_out * sqrt(eps + s_var * (var_ptr[i] - zp_var));
    float tmp_a = s_in / tmp;
    float tmp_b = zp_out - tmp_a * zp_in - (s_mean * (mean_ptr[i] - zp_mean)) / tmp;
    alpha_addr_[i] = tmp_a;
    beta_addr_[i] = tmp_b;
  }

  return RET_OK;
}

int BatchNormInt8Coder::InitFusedConstTensor() {
  CHECK_NULL_RETURN(batchnorm_param_);
  MS_CHECK_TRUE(input_tensors_.size() >= DIMENSION_5D, "input tensors number not match");
  Tensor *scale = input_tensors_.at(1);
  Tensor *offset = input_tensors_.at(kTwo);
  Tensor *mean = input_tensors_.at(kThree);
  Tensor *variance = input_tensors_.at(kFour);

  auto scale_ptr = reinterpret_cast<int8_t *>(scale->MutableData());
  auto offset_ptr = reinterpret_cast<int8_t *>(offset->MutableData());
  auto mean_ptr = reinterpret_cast<int8_t *>(mean->MutableData());
  auto var_ptr = reinterpret_cast<int8_t *>(variance->MutableData());

  MS_CHECK_PTR(scale_ptr);
  MS_CHECK_PTR(offset_ptr);
  MS_CHECK_PTR(mean_ptr);
  MS_CHECK_PTR(var_ptr);

  alpha_addr_ = reinterpret_cast<float *>(
    allocator_->Malloc(kNumberTypeFloat, mean->ElementsNum() * sizeof(float), kOfflinePackWeight));
  MS_CHECK_PTR(alpha_addr_);
  beta_addr_ = reinterpret_cast<float *>(
    allocator_->Malloc(kNumberTypeFloat, variance->ElementsNum() * sizeof(float), kOfflinePackWeight));
  MS_CHECK_PTR(beta_addr_);
  float eps = batchnorm_param_->epsilon_;
  float mul_12 = quant_param_.in_.scale_ * quant_param_.scale_.scale_;
  float mul_24 = quant_param_.scale_.scale_ * quant_param_.mean_.scale_;
  float div_36 = quant_param_.bias_.scale_ / quant_param_.out_.scale_;
  for (int i = 0; i < channel_; ++i) {
    float tmp = quant_param_.out_.scale_ * sqrt(eps + quant_param_.var_.scale_ * (var_ptr[i] - quant_param_.var_.zp_));
    float tmp_a = (mul_12 * (scale_ptr[i] - quant_param_.scale_.zp_)) / tmp;
    float tmp_b = quant_param_.out_.zp_ + div_36 * (offset_ptr[i] - quant_param_.bias_.zp_) -
                  tmp_a * quant_param_.in_.zp_ -
                  (mul_24 * (scale_ptr[i] - quant_param_.scale_.zp_) * (mean_ptr[i] - quant_param_.mean_.zp_)) / tmp;
    alpha_addr_[i] = tmp_a;
    beta_addr_[i] = tmp_b;
  }

  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_FusedBatchNorm, CPUOpCoderCreator<BatchNormInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_BatchNorm, CPUOpCoderCreator<BatchNormInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
