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

#include "coder/opcoders/nnacl/int8/cumsum_int8_coder.h"
#include <climits>
#include <cstdint>
#include "coder/allocator/allocator.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "nnacl_c/int8/quantize.h"

using mindspore::schema::PrimitiveType_CumSum;

namespace mindspore::lite::micro::nnacl {
int CumSumInt8Coder::ReadAxis() {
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

int CumSumInt8Coder::Resize() {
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

int CumSumInt8Coder::InitQuantArgs() {
  auto input_quant_params = input_tensor_->quant_params();
  auto output_quant_params = output_tensor_->quant_params();
  MS_CHECK_TRUE_MSG(!input_quant_params.empty(), RET_ERROR, "Cumsum input quant params is empty.");
  MS_CHECK_TRUE_MSG(!output_quant_params.empty(), RET_ERROR, "Cumsum output quant params is empty.");
  const auto &input_quant = input_quant_params.front();
  const auto &output_quant = output_quant_params.front();
  MS_CHECK_TRUE_MSG(input_quant.scale > 0, RET_ERROR, "Cumsum input quant scale should be greater than 0.");
  MS_CHECK_TRUE_MSG(output_quant.scale > 0, RET_ERROR, "Cumsum output quant scale should be greater than 0.");
  quant_arg_.input_zp_ = input_quant.zeroPoint;
  quant_arg_.output_zp_ = output_quant.zeroPoint;
  quant_arg_.output_activation_min_ = INT8_MIN;
  quant_arg_.output_activation_max_ = INT8_MAX;

  QuantizeRoundParameterWithDoublePrecision(input_quant.scale / output_quant.scale, &quant_arg_.multiplier_,
                                            &quant_arg_.left_shift_, &quant_arg_.right_shift_);
  return RET_OK;
}

int CumSumInt8Coder::Prepare(CoderContext *const context) {
  param_ = reinterpret_cast<CumSumParameter *>(parameter_);
  MS_CHECK_PTR(param_);
  MS_CHECK_RET_CODE(ReadAxis(), "Read cumsum axis failed.");
  MS_CHECK_RET_CODE(Resize(), "Resize cumsum coder failed.");
  MS_CHECK_RET_CODE(InitQuantArgs(), "Init cumsum quant args failed.");
  return RET_OK;
}

int CumSumInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/cumsum_int8.h",
            "nnacl_c/int8/fixed_point.h",
          },
          {
            "cumsum_int8.c",
            "fixed_point.c",
          });

  NNaclInt8Serializer code;
  code.CodeBaseStruct("CumsumInt8QuantArg", "cumsum_quant_arg", quant_arg_.input_zp_, quant_arg_.output_zp_,
                      quant_arg_.output_activation_min_, quant_arg_.output_activation_max_, quant_arg_.multiplier_,
                      quant_arg_.left_shift_, quant_arg_.right_shift_);

  if (!axis_is_runtime_) {
    if (param_->reverse_) {
      code.CodeFunction("CumsumReverseInt8", input_tensor_, output_tensor_, outer_dim_, axis_dim_, inner_dim_,
                        param_->exclusive_, "&cumsum_quant_arg");
    } else {
      code.CodeFunction("CumsumInt8", input_tensor_, output_tensor_, outer_dim_, axis_dim_, inner_dim_,
                        param_->exclusive_, "&cumsum_quant_arg");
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

    code.CodeFunction("CumsumInt8WithRuntimeAxis", input_tensor_, output_tensor_, input_shape, rank_, axis,
                      param_->exclusive_, param_->reverse_, "&cumsum_quant_arg");
    context->AppendCode(code.str());
    return RET_OK;
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_CumSum, CPUOpCoderCreator<CumSumInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
