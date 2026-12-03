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

#include "coder/opcoders/nnacl/int8/arithmetic_compare_int8_coder.h"
#include "coder/log.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "include/errorcode.h"
#include "schema/model_generated.h"

using mindspore::schema::PrimitiveType_Equal;
using mindspore::schema::PrimitiveType_Greater;
using mindspore::schema::PrimitiveType_GreaterEqual;
using mindspore::schema::PrimitiveType_LessEqual;

namespace mindspore::lite::micro::nnacl {
namespace {
constexpr size_t kCompareInputNum = 2;
constexpr size_t kCompareOutputNum = 1;
}  // namespace

int ArithmeticCompareInt8Coder::Prepare(CoderContext *const context) {
  CHECK_LESS_RETURN(input_tensors().size(), kCompareInputNum);
  CHECK_LESS_RETURN(output_tensors().size(), kCompareOutputNum);
  input0_ = input_tensors().at(0);
  input1_ = input_tensors().at(1);
  auto *output = output_tensor_;
  CHECK_NULL_RETURN(input0_);
  CHECK_NULL_RETURN(input1_);
  CHECK_NULL_RETURN(output);

  if (input0_->data_type() != kNumberTypeInt8 || input1_->data_type() != kNumberTypeInt8 ||
      (output->data_type() != kNumberTypeUInt8 && output->data_type() != kNumberTypeBool)) {
    MS_LOG(ERROR) << "INT8 comparison coder expects int8 inputs and uint8/bool output.";
    return RET_ERROR;
  }

  switch (parameter_->type_) {
    case PrimitiveType_Equal:
      arithmetic_run_ = "ElementEqualInt8";
      break;
    case PrimitiveType_Greater:
      arithmetic_run_ = "ElementGreaterInt8";
      break;
    case PrimitiveType_GreaterEqual:
      arithmetic_run_ = "ElementGreaterEqualInt8";
      break;
    case PrimitiveType_LessEqual:
      arithmetic_run_ = "ElementLessEqualInt8";
      break;
    default:
      MS_LOG(ERROR) << "Unsupported INT8 comparison primitive: " << parameter_->type_;
      return RET_ERROR;
  }

  auto in0_quant_args = input0_->quant_params();
  auto in1_quant_args = input1_->quant_params();
  CHECK_LESS_RETURN(in0_quant_args.size(), 1);
  CHECK_LESS_RETURN(in1_quant_args.size(), 1);
  in0_scale_ = static_cast<float>(in0_quant_args.front().scale);
  in0_zp_ = in0_quant_args.front().zeroPoint;
  in1_scale_ = static_cast<float>(in1_quant_args.front().scale);
  in1_zp_ = in1_quant_args.front().zeroPoint;

  element_num_ = static_cast<int32_t>(output->ElementsNum());
  arith_para_ = reinterpret_cast<ArithmeticParameter *>(parameter_);
  arith_para_->broadcasting_ = (input0_->shape() != input1_->shape());
  if (arith_para_->broadcasting_) {
    CalcMultiplesAndStrides(arith_para_);
  }
  return RET_OK;
}

int ArithmeticCompareInt8Coder::DoCode(CoderContext *const context) {
  Collect(context, {"nnacl_c/int8/arithmetic_int8.h"}, {"arithmetic_int8.c", "arithmetic_base.c"});

  NNaclInt8Serializer code;
  code << "  ArithmeticQuantArg quant_arg_0;\n";
  code << "  quant_arg_0.in0_args_.scale_ = " << in0_scale_ << ";\n";
  code << "  quant_arg_0.in0_args_.zp_ = " << in0_zp_ << ";\n";
  code << "  quant_arg_0.in1_args_.scale_ = " << in1_scale_ << ";\n";
  code << "  quant_arg_0.in1_args_.zp_ = " << in1_zp_ << ";\n";

  if (arith_para_->broadcasting_) {
    tile0_data_ = static_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, output_tensor_->Size(), kWorkspace));
    tile1_data_ = static_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, output_tensor_->Size(), kWorkspace));
    if (tile0_data_ == nullptr || tile1_data_ == nullptr) {
      MS_LOG(ERROR) << "Failed to allocate INT8 comparison broadcast workspace.";
      return RET_ERROR;
    }
    code.CodeStruct("arith_para", *arith_para_);
    code.CodeFunction("TileDimensionsInt8", input0_, input1_, tile0_data_, tile1_data_, "&arith_para");
    code.CodeFunction(arithmetic_run_, tile0_data_, tile1_data_, output_tensor_, element_num_, "&quant_arg_0");
  } else {
    code.CodeFunction(arithmetic_run_, input0_, input1_, output_tensor_, element_num_, "&quant_arg_0");
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Equal, CPUOpCoderCreator<ArithmeticCompareInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Greater, CPUOpCoderCreator<ArithmeticCompareInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_GreaterEqual,
                   CPUOpCoderCreator<ArithmeticCompareInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_LessEqual, CPUOpCoderCreator<ArithmeticCompareInt8Coder>)

}  // namespace mindspore::lite::micro::nnacl
