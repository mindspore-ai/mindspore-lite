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

#include "coder/opcoders/nnacl/int8/fill_int8_coder.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"

using mindspore::schema::PrimitiveType_Fill;

namespace mindspore::lite::micro::nnacl {
int FillInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(input_tensors().size() >= C2NUM, RET_ERROR, "FillInt8Coder input tensors empty");
  MS_CHECK_PTR(input_tensors().at(0));
  MS_CHECK_PTR(output_tensor_);
  auto *in_tensor = input_tensors().at(0);
  auto in_quant_args = in_tensor->quant_params();
  MS_CHECK_TRUE_MSG(!in_quant_args.empty(), RET_ERROR, "FillInt8Coder input quant params empty");
  quant_arg_.in_scale_ = static_cast<float>(in_quant_args.at(0).scale);
  quant_arg_.in_zp_ = in_quant_args.at(0).zeroPoint;

  auto out_quant_args = output_tensor_->quant_params();
  MS_CHECK_TRUE_MSG(!out_quant_args.empty(), RET_ERROR, "FillInt8Coder output quant params empty");
  quant_arg_.out_scale_ = static_cast<float>(out_quant_args.at(0).scale);
  quant_arg_.out_zp_ = out_quant_args.at(0).zeroPoint;
  MS_CHECK_TRUE_MSG(quant_arg_.out_scale_ > 0.0f, RET_ERROR, "FillInt8Coder output scale invalid");

  return RET_OK;
}

int FillInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/fill_int8.h",
          },
          {
            "fill_int8.c",
          });
  NNaclInt8Serializer code;
  MS_CHECK_TRUE_MSG(!output_tensors().empty(), RET_ERROR, "FillInt8Coder output tensors empty");
  auto input_str = allocator_->GetRuntimeAddr(input_tensors().at(0), input_tensors().at(0)->IsConst());
  auto output_str = allocator_->GetRuntimeAddr(output_tensors().at(0));
  int output_size = static_cast<int>(output_tensor_->ElementsNum());
  MS_CHECK_FALSE(output_size <= 0, RET_ERROR);
  code.CodeBaseStruct("FillQuantArg", "fill_quant", quant_arg_.in_scale_, quant_arg_.in_zp_, quant_arg_.out_scale_,
                      quant_arg_.out_zp_);
  code.CodeFunction("FillInt8", output_str, output_size, input_str, "&fill_quant");
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Fill, CPUOpCoderCreator<FillInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
