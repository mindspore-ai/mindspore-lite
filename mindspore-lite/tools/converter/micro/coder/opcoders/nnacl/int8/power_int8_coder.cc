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

#include "coder/opcoders/nnacl/int8/power_int8_coder.h"
#include <limits>
#include "include/errorcode.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_PowFusion;

namespace mindspore::lite::micro::nnacl {
int PowerInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_RET(input_tensors_.size() == DIMENSION_2D, RET_ERROR);
  exp_tensor_ = input_tensors_.at(kWeightIndex);
  MS_CHECK_PTR(exp_tensor_);

  broadcast_ = !(input_tensor_->shape() == exp_tensor_->shape());

  scale_ = reinterpret_cast<PowParameter *>(parameter_)->scale_;
  shift_ = reinterpret_cast<PowParameter *>(parameter_)->shift_;

  if (input_tensor_->quant_params().size() != 0 && exp_tensor_->quant_params().size() != 0 &&
      output_tensor_->quant_params().size() != 0) {
    quant_arg_.in_args_.scale_ = static_cast<float>(input_tensor_->quant_params().front().scale);
    quant_arg_.in_args_.zp_ = input_tensor_->quant_params().front().zeroPoint;
    quant_arg_.exp_args_.scale_ = static_cast<float>(exp_tensor_->quant_params().front().scale);
    quant_arg_.exp_args_.zp_ = exp_tensor_->quant_params().front().zeroPoint;
    quant_arg_.out_args_.scale_ = static_cast<float>(output_tensor_->quant_params().front().scale);
    quant_arg_.out_args_.zp_ = output_tensor_->quant_params().front().zeroPoint;
  } else {
    quant_arg_.in_args_.scale_ = 1.0;
    quant_arg_.in_args_.zp_ = 0;
    quant_arg_.exp_args_.scale_ = 1.0;
    quant_arg_.exp_args_.zp_ = 0;
    quant_arg_.out_args_.scale_ = 1.0;
    quant_arg_.out_args_.zp_ = 0;
  }

  quant_arg_.output_activation_min_ = std::numeric_limits<int8_t>::min();
  quant_arg_.output_activation_max_ = std::numeric_limits<int8_t>::max();

  return RET_OK;
}

int PowerInt8Coder::DoCode(CoderContext *const context) {
  int size = output_tensor_->ElementsNum();
  if (support_parallel_) {
    thread_num_ = 1;
  }
  MS_CHECK_TRUE(thread_num_ > 0, "thread_num_ <= 0");
  int stride = UP_DIV(size, thread_num_);
  int len = MSMIN(stride, size - stride * kDefaultTaskId);

  Collect(context,
          {
            "nnacl_c/pow_parameter.h",
            "nnacl_c/int8/power_int8.h",
          },
          {
            "power_int8.c",
          });

  NNaclInt8Serializer code;
  code.CodeStruct("pow_quant_arg", quant_arg_);
  int scale_int = static_cast<int>(scale_);
  int shift_int = static_cast<int>(shift_);
  bool is_scalar_broadcast = broadcast_ && (exp_tensor_->ElementsNum() == 1);
  if (broadcast_ && !is_scalar_broadcast) {
    PowParameter *pow_param = reinterpret_cast<PowParameter *>(parameter_);
    code.CodeStruct("pow_parameter", *pow_param);
    code.CodeFunction("PowerInt8WithBroadcast", input_tensor_, exp_tensor_, output_tensor_, len, "&pow_quant_arg",
                      scale_int, shift_int, "&pow_parameter");
  } else {
    code.CodeFunction("PowerInt8", input_tensor_, exp_tensor_, output_tensor_, len, "&pow_quant_arg", broadcast_,
                      scale_int, shift_int);
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_PowFusion, CPUOpCoderCreator<PowerInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
