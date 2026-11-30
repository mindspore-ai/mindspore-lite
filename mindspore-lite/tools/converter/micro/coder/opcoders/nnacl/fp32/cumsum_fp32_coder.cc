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

#include "coder/opcoders/nnacl/fp32/cumsum_fp32_coder.h"
#include <cstdint>
#include "coder/allocator/allocator.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"

using mindspore::schema::PrimitiveType_CumSum;

namespace mindspore::lite::micro::nnacl {
int CumSumFP32Coder::ReadAxis() {
  MS_CHECK_TRUE(input_tensors_.size() == C2NUM, "Cumsum should have two input tensors.");
  Tensor *axis_tensor = input_tensors_.at(SECOND_INPUT);
  MS_CHECK_PTR(axis_tensor);
  MS_CHECK_TRUE_MSG(axis_tensor->ElementsNum() == 1, RET_ERROR, "Cumsum axis should contain one element.");

  // ONNX converter normalizes int64/int32 axis inputs to int32 before micro codegen.
  // Keep this check to fail fast if that dtype adjustment is bypassed or disabled.
  MS_CHECK_TRUE_MSG(axis_tensor->data_type() == kNumberTypeInt || axis_tensor->data_type() == kNumberTypeInt32,
                    RET_ERROR,
                    "Cumsum axis should be int32 after dtype conversion, but got " << axis_tensor->data_type());
  if (axis_tensor->IsConst()) {
    MS_CHECK_TRUE_MSG(axis_tensor->data() != nullptr, RET_ERROR, "Cumsum axis data is nullptr.");
    param_->axis_ = static_cast<int>(reinterpret_cast<int32_t *>(axis_tensor->data())[0]);
    axis_is_runtime_ = false;
  } else {
    axis_runtime_addr_ = MemoryAllocator::GetInstance()->GetRuntimeAddr(axis_tensor);
    axis_is_runtime_ = true;
  }
  return RET_OK;
}

int CumSumFP32Coder::Resize() {
  MS_CHECK_PTR(param_);
  MS_CHECK_PTR(input_tensor_);

  const auto &input_shape = input_tensor_->shape();
  MS_CHECK_TRUE_MSG(!input_shape.empty(), RET_ERROR, "Cumsum input rank should be greater than 0.");

  int rank = static_cast<int>(input_shape.size());

  if (!axis_is_runtime_) {
    int axis = param_->axis_ < 0 ? param_->axis_ + rank : param_->axis_;
    MS_CHECK_TRUE_MSG(axis >= 0 && axis < rank, RET_ERROR, "Cumsum axis is out of range for input rank.");
    param_->axis_ = axis;

    outer_dim_ = 1;
    for (int i = 0; i < axis; ++i) {
      outer_dim_ *= input_shape.at(i);
    }
    axis_dim_ = input_shape.at(axis);

    inner_dim_ = 1;
    for (int i = axis + 1; i < rank; ++i) {
      inner_dim_ *= input_shape.at(i);
    }
  } else {
    rank_ = rank;
    input_shape_ = input_shape;
  }
  return RET_OK;
}

int CumSumFP32Coder::Prepare(CoderContext *const context) {
  param_ = reinterpret_cast<CumSumParameter *>(parameter_);
  MS_CHECK_PTR(param_);
  MS_CHECK_RET_CODE(ReadAxis(), "Read cumsum axis failed.");
  MS_CHECK_RET_CODE(Resize(), "Resize cumsum coder failed.");
  return RET_OK;
}

int CumSumFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/cumsum_fp32.h",
          },
          {
            "cumsum_fp32.c",
          });

  NNaclFp32Serializer code;
  if (!axis_is_runtime_) {
    if (param_->reverse_) {
      code.CodeFunction("CumsumReverse", input_tensor_, output_tensor_, outer_dim_, axis_dim_, inner_dim_,
                        param_->exclusive_);
    } else {
      code.CodeFunction("Cumsum", input_tensor_, output_tensor_, outer_dim_, axis_dim_, inner_dim_, param_->exclusive_);
    }
  } else {
    std::string input_shape = "(int[]){";
    for (size_t i = 0; i < input_shape_.size(); ++i) {
      if (i > 0) {
        input_shape += ", ";
      }
      input_shape += std::to_string(input_shape_[i]);
    }
    input_shape += "}";
    auto axis = "(" + axis_runtime_addr_ + ")[0]";

    code.CodeFunction("CumsumWithRuntimeAxis", input_tensor_, output_tensor_, input_shape, rank_, axis,
                      param_->exclusive_, param_->reverse_);
    context->AppendCode(code.str());
    return RET_OK;
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_CumSum, CPUOpCoderCreator<CumSumFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
