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

#include "coder/opcoders/nnacl/int8/l2norm_int8_coder.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_L2NormalizeFusion;

namespace mindspore::lite::micro::nnacl {
const int kPrecisionQ15 = 15;
int L2NormInt8Coder::Prepare(CoderContext *const context) {
  l2_norm_param_ = reinterpret_cast<L2NormParameter *>(parameter_);
  CHECK_NULL_RETURN(l2_norm_param_);
  CHECK_LESS_RETURN(input_tensors_.size(), C1NUM);
  CHECK_LESS_RETURN(output_tensors_.size(), C1NUM);
  input = input_tensors_.at(0);
  output = output_tensors_.at(0);
  CHECK_NULL_RETURN(input);
  CHECK_NULL_RETURN(output);
  CHECK_LESS_RETURN(input->quant_params().size(), 1);
  CHECK_LESS_RETURN(output->quant_params().size(), 1);
  param_.in_.scale_ = input->quant_params().front().scale;
  param_.out_.scale_ = output->quant_params().front().scale;
  param_.in_.zp_ = input->quant_params().front().zeroPoint;
  param_.out_.zp_ = output->quant_params().front().zeroPoint;
  float divisor = 128.0f * param_.out_.scale_;
  float multiplier_f = 1.0f / divisor;
  param_.out_shift_ = kPrecisionQ15;
  if (multiplier_f > (float)INT_MAX / (1 << kPrecisionQ15)) {
    param_.out_multiplier_ = INT_MAX;
  } else {
    param_.out_multiplier_ = (int32_t)roundf(multiplier_f * (1 << kPrecisionQ15));
  }

  l2_norm_param_->op_parameter_.thread_num_ = 1;
  l2_norm_param_->data_num_ = input_tensors_.at(kInputIndex)->ElementsNum();
  CHECK_NOT_EQUAL_RETURN(output_tensors_.at(kOutputIndex)->ElementsNum(), l2_norm_param_->data_num_);
  auto shape = input_tensors_.at(kInputIndex)->shape();
  l2_norm_param_->shape_num_ = shape.size();
  for (size_t i = 0; i < l2_norm_param_->axis_num_; ++i) {
    if (l2_norm_param_->axis_[i] < 0) {
      l2_norm_param_->axis_[i] += static_cast<int>(shape.size());
    }
  }
  return RET_OK;
}

int L2NormInt8Coder::DoCode(CoderContext *context) {
  NNaclInt8Serializer code;
  CHECK_NULL_RETURN(l2_norm_param_);
  CHECK_LESS_RETURN(input_tensors_.size(), 1);
  auto shape = input_tensors_.at(kInputIndex)->shape();
  MS_CHECK_TRUE_MSG(!shape.empty(), RET_ERROR, "Input shape of L2Norm is empty.");
  code.CodeArray("in_shape", shape.data(), shape.size(), false);
  code.CodeStruct("param", param_);
  code.CodeStruct("l2_norm_param", *l2_norm_param_);
  if (l2_norm_param_->axis_num_ == 1 && l2_norm_param_->axis_[0] == static_cast<int>(l2_norm_param_->shape_num_) - 1) {
    int outer_size = l2_norm_param_->data_num_ / shape[static_cast<int>(l2_norm_param_->shape_num_) - 1];
    code.CodeFunction("L2NormalizationInt8", input_tensor_, output_tensor_, "&l2_norm_param", "&param", 0, outer_size);
  } else if (l2_norm_param_->axis_num_ == 1) {
    int target_axis = l2_norm_param_->axis_[0];
    int axis_size = shape[target_axis];
    int left_size = 1;
    for (int i = 0; i < target_axis; ++i) {
      left_size *= shape[i];
    }
    int stride = 1;
    for (int i = target_axis + 1; i < static_cast<int>(l2_norm_param_->shape_num_); ++i) {
      stride *= shape[i];
    }
    int outer_size = left_size * stride;
    code.CodeFunction("L2NormalizationWithAxisInt8", input_tensor_, output_tensor_, "&l2_norm_param", "&param",
                      target_axis, axis_size, stride, left_size, 0, outer_size);
  } else {
    return RET_ERROR;
  }

  Collect(context,
          {
            "nnacl_c/int8/l2_norm_int8.h",
            "nnacl_c/int8/fixed_point.h",
          },
          {
            "l2_norm_int8.c",
            "fixed_point.c",
          });
  context->AppendCode(code.str());

  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_L2NormalizeFusion, CPUOpCoderCreator<L2NormInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
