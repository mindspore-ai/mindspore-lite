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

#include "coder/opcoders/nnacl/int8/arithmetic_self_int8_coder.h"
#include <algorithm>
#include <limits>
#include "include/errorcode.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"

using mindspore::schema::PrimitiveType_Abs;
using mindspore::schema::PrimitiveType_Ceil;
using mindspore::schema::PrimitiveType_Cos;
using mindspore::schema::PrimitiveType_Erf;
using mindspore::schema::PrimitiveType_ExpFusion;
using mindspore::schema::PrimitiveType_Floor;
using mindspore::schema::PrimitiveType_Log;
using mindspore::schema::PrimitiveType_LogicalNot;
using mindspore::schema::PrimitiveType_Neg;
using mindspore::schema::PrimitiveType_Reciprocal;
using mindspore::schema::PrimitiveType_Round;
using mindspore::schema::PrimitiveType_Rsqrt;
using mindspore::schema::PrimitiveType_Sin;
using mindspore::schema::PrimitiveType_Sqrt;
using mindspore::schema::PrimitiveType_Square;

namespace mindspore::lite::micro::nnacl {
int ArithmeticSelfInt8Coder::Prepare(CoderContext *context) {
  CHECK_LESS_RETURN(input_tensors_.size(), kInputIndex + 1);
  CHECK_LESS_RETURN(output_tensors_.size(), kOutputIndex + 1);
  auto *input_tensor = input_tensors_.at(kInputIndex);
  CHECK_NULL_RETURN(input_tensor);
  auto in_quant_args = input_tensor->quant_params();
  auto *out_tensor = output_tensors_.at(kOutputIndex);
  auto out_quant_args = out_tensor->quant_params();

  // Neg supports native int8 models without explicit quant params:
  // use identity scale=1,zp=0 -> Int8ElementNegative computes y=clamp(-x)
  bool is_neg_native_int8 =
    (parameter_->type_ == PrimitiveType_Neg && (in_quant_args.empty() || out_quant_args.empty()));
  if (is_neg_native_int8) {
    param_.quant_arg_.in_args_.scale_ = 1.0f;
    param_.quant_arg_.in_args_.zp_ = 0;
    param_.quant_arg_.out_args_.scale_ = 1.0f;
    param_.quant_arg_.out_args_.zp_ = 0;
  } else {
    CHECK_LESS_RETURN(in_quant_args.size(), 1);
    param_.quant_arg_.in_args_.scale_ = in_quant_args.front().scale;
    param_.quant_arg_.in_args_.zp_ = in_quant_args.front().zeroPoint * (-1);

    CHECK_LESS_RETURN(out_quant_args.size(), 1);
    param_.quant_arg_.out_args_.scale_ = out_quant_args.front().scale;
    param_.quant_arg_.out_args_.zp_ = out_quant_args.front().zeroPoint;
  }

  param_.quant_arg_.output_activation_max_ = std::numeric_limits<int8_t>::max();
  param_.quant_arg_.output_activation_min_ = std::numeric_limits<int8_t>::min();

  if (parameter_->type_ == PrimitiveType_Square) {
    const double real_multiplier =
      (param_.quant_arg_.in_args_.scale_ * param_.quant_arg_.in_args_.scale_) / param_.quant_arg_.out_args_.scale_;

    int right_shift = 0;
    QuantizeMultiplierSmallerThanOne(real_multiplier, &param_.quant_arg_.output_multiplier_, &right_shift);

    param_.quant_arg_.shift_left_ = right_shift < 0 ? -right_shift : 0;
    param_.quant_arg_.shift_right_ = right_shift > 0 ? right_shift : 0;
  }

  switch (parameter_->type_) {
    case PrimitiveType_Round:
      arithmeticSelf_run_ = "Int8ElementRound";
      break;
    case PrimitiveType_Floor:
      arithmeticSelf_run_ = "Int8ElementFloor";
      break;
    case PrimitiveType_Ceil:
      arithmeticSelf_run_ = "Int8ElementCeil";
      break;
    case PrimitiveType_Abs:
      arithmeticSelf_run_ = "Int8ElementAbs";
      break;
    case PrimitiveType_Sin:
      arithmeticSelf_run_ = "Int8ElementSin";
      break;
    case PrimitiveType_Cos:
      arithmeticSelf_run_ = "Int8ElementCos";
      break;
    case PrimitiveType_ExpFusion:
      arithmeticSelf_run_ = "Int8ElementExp";
      break;
    case PrimitiveType_Log:
      arithmeticSelf_run_ = "Int8ElementLog";
      break;
    case PrimitiveType_Sqrt:
      arithmeticSelf_run_ = "Int8ElementSqrt";
      break;
    case PrimitiveType_Rsqrt:
      arithmeticSelf_run_ = "Int8ElementRsqrt";
      break;
    case PrimitiveType_Square:
      arithmeticSelf_run_ = "Int8ElementSquare";
      break;
    case PrimitiveType_LogicalNot:
      arithmeticSelf_run_ = "Int8ElementLogicalNot";
      break;
    case PrimitiveType_Reciprocal:
      arithmeticSelf_run_ = "Int8ElementReciprocal";
      break;
    case PrimitiveType_Erf:
      arithmeticSelf_run_ = "Int8ElementErf";
      break;
    case PrimitiveType_Neg:
      arithmeticSelf_run_ = "Int8ElementNegative";
      break;
    default:
      MS_LOG(ERROR) << "Unknown op type " << parameter_->type_;
      return RET_ERROR;
  }
  return RET_OK;
}

int ArithmeticSelfInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/arithmetic_self_int8.h",
            "nnacl_c/int8/arithmetic_self_kernel_int8.h",
            "nnacl_c/int8/fixed_point.h",
          },
          {
            "arithmetic_self_int8.c",
            "arithmetic_self_kernel_int8.c",
            "fixed_point.c",
          });
  NNaclInt8Serializer code;
  code.CodeStruct("param", param_.quant_arg_);
  code.CodeFunction(arithmeticSelf_run_, input_tensor_, output_tensor_, input_tensor_->ElementsNum(), "param");

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Round, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Floor, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Ceil, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Abs, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Sin, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Cos, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ExpFusion, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Log, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Sqrt, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Rsqrt, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Square, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_LogicalNot, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Reciprocal, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Neg, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Erf, CPUOpCoderCreator<ArithmeticSelfInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
