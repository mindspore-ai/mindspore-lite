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
#include "coder/opcoders/nnacl/fp32/l2norm_fp32_coder.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_L2NormalizeFusion;

namespace mindspore::lite::micro::nnacl {
int L2NormFP32Coder::Prepare(CoderContext *const context) {
  param_ = reinterpret_cast<L2NormParameter *>(parameter_);
  CHECK_NULL_RETURN(param_);
  CHECK_LESS_RETURN(input_tensors_.size(), 1);
  CHECK_LESS_RETURN(output_tensors_.size(), 1);
  param_->op_parameter_.thread_num_ = 1;
  param_->data_num_ = input_tensors_.at(kInputIndex)->ElementsNum();
  CHECK_NOT_EQUAL_RETURN(output_tensors_.at(kOutputIndex)->ElementsNum(), param_->data_num_);
  auto shape = input_tensors_.at(kInputIndex)->shape();
  param_->shape_num_ = shape.size();
  for (size_t i = 0; i < param_->axis_num_; ++i) {
    if (param_->axis_[i] < 0) {
      param_->axis_[i] += static_cast<int>(shape.size());
    }
  }
  return RET_OK;
}

int L2NormFP32Coder::DoCode(CoderContext *const context) {
  NNaclFp32Serializer code;
  CHECK_NULL_RETURN(param_);
  CHECK_LESS_RETURN(input_tensors_.size(), 1);
  auto shape = input_tensors_.at(kInputIndex)->shape();
  MS_CHECK_TRUE_MSG(!shape.empty(), RET_ERROR, "Input shape of L2Norm is empty.");
  code.CodeArray("in_shape", shape.data(), shape.size(), false);
  // l2_norm_fp32.c reads param->shape_[i]; a bare pointer cannot cross code
  // generation, so materialize the shape as a static array and point at it.
  auto in_shape = input_tensors_.at(kInputIndex)->shape();
  code << "  static const int l2_norm_shape_[] = {";
  for (size_t i = 0; i < in_shape.size(); ++i) {
    code << (i == 0 ? "" : ", ") << in_shape.at(i);
  }
  code << "};\n";
  code.CodeStruct("l2_norm_parm", *param_);
  code << "  l2_norm_parm.shape_ = (int *)l2_norm_shape_;\n";
  Collect(context, {"nnacl_c/fp32/l2_norm_fp32.h"}, {"l2_norm_fp32.c"});
  if (param_->axis_num_ == 1 && param_->axis_[0] == static_cast<int>(param_->shape_num_) - 1) {
    CHECK_LESS_RETURN(shape[static_cast<int>(param_->shape_num_) - 1], 0);
    int outer_size = param_->data_num_ / shape[static_cast<int>(param_->shape_num_) - 1];
    code.CodeFunction("ThreadTrailingAxis", input_tensor_, output_tensor_, "&l2_norm_parm", 0, outer_size);
  } else if (param_->axis_num_ == 1) {
    int target_axis = param_->axis_[0];
    if (target_axis < 0 || target_axis >= static_cast<int>(shape.size())) {
      MS_LOG(ERROR) << "L2NormFP32Coder invalid axis: " << target_axis << ", shape size: " << shape.size();
      return RET_ERROR;
    }
    int axis_size = shape[target_axis];
    int left_size = 1;
    for (int i = 0; i < target_axis; ++i) {
      left_size *= shape[i];
    }
    int stride = 1;
    for (int i = target_axis + 1; i < static_cast<int>(param_->shape_num_); ++i) {
      stride *= shape[i];
    }
    int outer_size = left_size * stride;
    code.CodeFunction("ThreadSpecifiedAxis", input_tensor_, output_tensor_, "&l2_norm_parm", target_axis, axis_size,
                      stride, left_size, 0, outer_size);
  } else {
    return RET_ERROR;
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_L2NormalizeFusion, CPUOpCoderCreator<L2NormFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
