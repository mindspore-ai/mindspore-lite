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

#include "coder/opcoders/nnacl/int8/arg_min_max_int8_coder.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"
#include "nnacl_c/int8/arg_min_max_int8.h"

using mindspore::schema::PrimitiveType_ArgMaxFusion;
using mindspore::schema::PrimitiveType_ArgMinFusion;

namespace mindspore::lite::micro::nnacl {
int ArgMinMaxInt8Coder::Prepare(CoderContext *const context) {
  auto argminmax_parameter = reinterpret_cast<ArgMinMaxParameter *>(OperatorCoder::parameter_);
  CHECK_NULL_RETURN(argminmax_parameter);
  CHECK_LESS_RETURN(input_tensors_.size(), 1);
  MS_CHECK_TRUE_MSG(output_tensors_.size() == 1, RET_ERROR, "Only support output the indices of elements");
  compute_.topk_ = argminmax_parameter->topk_;
  compute_.axis_ = argminmax_parameter->axis_;
  compute_.keep_dims_ = argminmax_parameter->keep_dims_;
  compute_.out_value_ = argminmax_parameter->out_value_;
  MS_CHECK_TRUE_MSG(!compute_.out_value_, RET_ERROR, "Only support output the indices of elements");
  compute_.get_max_ = parameter_->type_ == PrimType_ArgMinFusion ? false : true;
  compute_.select_last_index_ = argminmax_parameter->select_last_index_;
  return ReSize();
}

int ArgMinMaxInt8Coder::ReSize() {
  Tensor *input_tensor = input_tensors_.at(FIRST_INPUT);
  CHECK_NULL_RETURN(input_tensor);
  std::vector<int> input_shapes = input_tensor->shape();
  MS_CHECK_TRUE_RET(!input_shapes.empty() && input_shapes.size() <= COMM_SHAPE_SIZE, RET_ERROR);
  ComputeStrides(input_shapes.data(), compute_.in_strides_, input_shapes.size());
  Tensor *output_tensor = output_tensors_.at(OUTPUT_INDEX);
  CHECK_NULL_RETURN(output_tensor);
  std::vector<int> output_shapes = output_tensor->shape();
  MS_CHECK_TRUE_RET(!output_shapes.empty() && output_shapes.size() <= COMM_SHAPE_SIZE, RET_ERROR);
  ComputeStrides(output_shapes.data(), compute_.out_strides_, output_shapes.size());
  compute_.dims_size_ = static_cast<int>(input_shapes.size());
  compute_.axis_ = compute_.axis_ < 0 ? compute_.axis_ + compute_.dims_size_ : compute_.axis_;
  MS_CHECK_TRUE_MSG(compute_.axis_ >= 0 && compute_.axis_ < compute_.dims_size_, RET_ERROR,
                    "ArgMinMax axis is out of range");
  MS_CHECK_TRUE_MSG(compute_.topk_ == 1, RET_ERROR, "Only support compute the indices of the max or min elements");
  return SetQuant();
}

int ArgMinMaxInt8Coder::SetQuant() {
  Tensor *input_tensor = input_tensors_.at(FIRST_INPUT);
  CHECK_NULL_RETURN(input_tensor);
  auto in_quant_args = input_tensor->quant_params();
  Tensor *output_tensor = output_tensors_.at(OUTPUT_INDEX);
  CHECK_NULL_RETURN(output_tensor);
  auto out_quant_args = output_tensor->quant_params();
  if (in_quant_args.size() != 0 && out_quant_args.size() != 0) {
    in_quant_arg_.scale_ = in_quant_args.front().scale;
    in_quant_arg_.zp_ = in_quant_args.front().zeroPoint;
    out_quant_arg_.scale_ = out_quant_args.front().scale;
    out_quant_arg_.zp_ = out_quant_args.front().zeroPoint;
  } else {
    in_quant_arg_.scale_ = 1.0;
    in_quant_arg_.zp_ = 0;
    out_quant_arg_.scale_ = 1.0;
    out_quant_arg_.zp_ = 0;
  }
  return RET_OK;
}

int ArgMinMaxInt8Coder::DoCode(CoderContext *context) {
  Collect(context,
          {
            "nnacl_c/int8/arg_min_max_int8.h",
            "nnacl_c/kernel/arg_min_max.h",
          },
          {
            "arg_min_max_int8.c",
          });
  NNaclInt8Serializer code;
  std::vector<int> input_shapes = input_tensor_->shape();
  MS_CHECK_TRUE_RET(!input_shapes.empty(), RET_ERROR);
  code.CodeArray("in_shape", input_shapes.data(), input_shapes.size(), true);
  code.CodeStruct("in_quant_arg", in_quant_arg_);
  code.CodeStruct("out_quant_arg", out_quant_arg_);
  code.CodeStruct("argminmax_compute", compute_);
  code.CodeFunction("Int8ArgMinMaxQuant", input_tensor_, output_tensor_, NULL, "in_shape", "&argminmax_compute",
                    "&in_quant_arg", "&out_quant_arg");
  context->AppendCode(code.str());
  return lite::RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ArgMinFusion, CPUOpCoderCreator<ArgMinMaxInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ArgMaxFusion, CPUOpCoderCreator<ArgMinMaxInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
