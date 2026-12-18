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
#include "coder/opcoders/nnacl/fp32/arg_min_max_fp32_coder.h"
#include <string>
#include <vector>
#include "nnacl_c/fp32/arg_min_max_fp32.h"
#include "nnacl_c/nnacl_common.h"
#include "nnacl_c/op_base.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"

using mindspore::schema::PrimitiveType_ArgMaxFusion;
using mindspore::schema::PrimitiveType_ArgMinFusion;

namespace mindspore::lite::micro::nnacl {
int ArgMinMaxFP32Coder::Prepare(CoderContext *const context) {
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

int ArgMinMaxFP32Coder::ReSize() {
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
  return RET_OK;
}

int ArgMinMaxFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/arg_min_max_fp32.h",
            "nnacl_c/kernel/arg_min_max.h",
          },
          {
            "arg_min_max_fp32.c",
          });
  NNaclFp32Serializer code;
  std::vector<int> input_shapes = input_tensor_->shape();
  MS_CHECK_TRUE_RET(!input_shapes.empty(), RET_ERROR);
  code.CodeArray("in_shape", input_shapes.data(), input_shapes.size(), true);
  code.CodeStruct("argminmax_compute", compute_);
  code.CodeFunction("ArgMinMaxFp32", input_tensor_, output_tensor_, NULL, "in_shape", "&argminmax_compute");

  context->AppendCode(code.str());
  return lite::RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_ArgMinFusion, CPUOpCoderCreator<ArgMinMaxFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_ArgMaxFusion, CPUOpCoderCreator<ArgMinMaxFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
