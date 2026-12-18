/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/fp32/power_fp32_coder.h"
#include <string>
#include <vector>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_PowFusion;

namespace mindspore::lite::micro::nnacl {
int PowerFP32Coder::Prepare(CoderContext *const context) {
  if (input_tensors_.size() == DIMENSION_2D) {
    exp_tensor_ = input_tensors_.at(kWeightIndex);
    MS_CHECK_PTR(exp_tensor_);
  }
  return RET_OK;
}

int PowerFP32Coder::DoCode(CoderContext *const context) {
  PowParameter *pow_param = reinterpret_cast<PowParameter *>(parameter_);
  scale_ = pow_param->scale_;
  shift_ = pow_param->shift_;
  int size = output_tensor_->ElementsNum();
  if (support_parallel_) {
    thread_num_ = 1;
  }
  MS_CHECK_TRUE(thread_num_ > 0, "thread_num_ <= 0");
  int stride = UP_DIV(size, thread_num_);
  int len = MSMIN(stride, size - stride * kDefaultTaskId);
  bool broadcast = false;
  bool is_scalar_broadcast = false;
  if (exp_tensor_ != NULL) {
    broadcast = !(input_tensor_->shape() == exp_tensor_->shape());
    is_scalar_broadcast = broadcast && (exp_tensor_->ElementsNum() == 1);
  }
  // generate code .h .c
  Collect(context,
          {
            "nnacl_c/pow_parameter.h",
            "nnacl_c/fp32/power_fp32.h",
          },
          {
            "power_fp32.c",
          });
  NNaclFp32Serializer code;
  if (exp_tensor_ == nullptr) {
    code.CodeStruct("pow_parameter", *pow_param);
    code.CodeFunction("Power", input_tensor_, "&pow_parameter.power_", output_tensor_, len, scale_, shift_, true);
  } else if (broadcast && !is_scalar_broadcast) {
    code.CodeStruct("pow_parameter", *pow_param);
    code.CodeFunction("PowerWithBroadcast", input_tensor_, exp_tensor_, output_tensor_, len, scale_, shift_,
                      "&pow_parameter");
  } else {
    code.CodeFunction("Power", input_tensor_, exp_tensor_, output_tensor_, len, scale_, shift_, broadcast);
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_PowFusion, CPUOpCoderCreator<PowerFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
