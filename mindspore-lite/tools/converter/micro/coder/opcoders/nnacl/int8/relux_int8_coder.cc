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

#include "coder/opcoders/nnacl/int8/relux_int8_coder.h"
#include "nnacl_c/fp32/activation_fp32.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/log.h"
#include "include/errorcode.h"

namespace mindspore::lite::micro::nnacl {
int ReluxInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_PTR(parameter_);
  type_ = (reinterpret_cast<ActivationParameter *>(parameter_))->type_;

  quant_arg_.input_arg.scale_ = input_tensor_->quant_params().front().scale;
  quant_arg_.input_arg.zp_ = input_tensor_->quant_params().front().zeroPoint;
  quant_arg_.output_arg.scale_ = output_tensor_->quant_params().front().scale;
  quant_arg_.output_arg.zp_ = output_tensor_->quant_params().front().zeroPoint;

  const double multiplier = quant_arg_.input_arg.scale_ / quant_arg_.output_arg.scale_;
  QuantizeRoundParameterWithDoublePrecision(multiplier, &quant_arg_.input_multiplier_, &quant_arg_.left_shift_,
                                            &quant_arg_.right_shift_);

  return RET_OK;
}

int ReluxInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/relux_int8.h",
            "nnacl_c/int8/fixed_point.h",
          },
          {
            "relux_int8.c",
            "fixed_point.c",
          });

  NNaclInt8Serializer code;

  int length = static_cast<int>(input_tensor_->ElementsNum());

  code.CodeStruct("quant_arg", quant_arg_);
  code.CodeFunction("ReluXInt8", input_tensor_, length, output_tensor_, "&quant_arg");

  context->AppendCode(code.str());

  return RET_OK;
}

int ReluxInt8Coder::CollectTrainingInfo(TrainingMemoryPlan *plan) {
  MS_CHECK_TRUE_MSG(plan != nullptr, RET_NULL_PTR, "training memory plan is nullptr.");
  const size_t dy_bytes = output_tensor_->ElementsNum() * sizeof(float);
  const size_t dx_bytes = input_tensor_->ElementsNum() * sizeof(float);
  TrainingTensorMemory tensor_memory(dy_bytes, dx_bytes, true);
  TrainingMemoryInfo memory_info(name(), tensor_memory);
  plan->RegisterMemory(memory_info);
  return RET_OK;
}

int ReluxInt8Coder::DoTrainingCode(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(training_memory_ != nullptr, RET_ERROR, "relu training memory is nullptr.");
  MS_CHECK_TRUE_MSG(training_memory_->tensor.dx_inplace, RET_NOT_SUPPORT, "relu training requires inplace dx.");
  MS_CHECK_TRUE_MSG(training_memory_->tensor.dy_offset == training_memory_->tensor.dx_offset, RET_ERROR,
                    "relu training dy/dx offsets must be the same.");

  Collect(context,
          {
            "nnacl_c/int8_grad/activation_grad_int8.h",
          },
          {
            "activation_grad_int8.c",
          });

  std::string code;
  MS_CHECK_RET_CODE(BuildTrainingMemoryPlanCode(&code), "build relu training memory plan code failed.");
  const auto grad_addr = TrainingDyAddr("float");
  const auto input_addr = allocator_->GetRuntimeAddr(input_tensor_);
  MS_CHECK_TRUE_MSG(!grad_addr.empty() && !input_addr.empty(), RET_ERROR, "relu training address is empty.");
  // ReLU backward only masks the incoming gradient. The planner assigns dx and dy to the same buffer, so the
  // generated kernel updates dy in place and that buffer becomes dx for the previous backward op.
  code += "    ReluXInt8Grad(" + grad_addr + ", " + input_addr + ", " + std::to_string(input_tensor_->ElementsNum()) +
          ", " + std::to_string(quant_arg_.input_arg.zp_) + ");\n";
  context->AppendCode(code);
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
