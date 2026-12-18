/**
 * Copyright 2021-2026 Huawei Technologies Co., Ltd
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
#include "nnacl_c/fp32/activation_fp32.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/config.h"
#include "coder/opcoders/nnacl/fp32/activation_fp32_coder.h"

using mindspore::schema::PrimitiveType_Activation;

namespace mindspore::lite::micro::nnacl {
namespace {
constexpr size_t kClipInputSizeOne = 1;
constexpr size_t kClipInputSizeTwo = 2;
}  // namespace
int ActivationFP32Coder::CollectFiles(CoderContext *const context) {
  const auto *activation_parameter = reinterpret_cast<ActivationParameter *>(parameter_);
  MS_CHECK_PTR(activation_parameter);
  // Custom math lib: sigmoid is emitted as an inline loop with the configured
  // symbol, so this node pulls no kernel sources at all.
  if (activation_parameter->type_ == schema::ActivationType_SIGMOID && !support_parallel_ &&
      Configurator::GetInstance()->micro_minimal() && Configurator::GetInstance()->math_lib_symbol() != "expf") {
    return RET_OK;
  }
  Collect(context,
          {
            "wrapper/fp32/activation_fp32_wrapper.h",
            "nnacl_c/fp32/activation_fp32.h",
          },
          {
            "activation_fp32_wrapper.c",
            "activation_fp32.c",
          });
  return RET_OK;
}

void ActivationFP32Coder::HardTanhCode(NNaclFp32Serializer *code, ActivationParameter *activation_parameter) {
  int count = input_tensor_->ElementsNum();
  if (activation_parameter->min_val_ > activation_parameter->max_val_) {
    activation_parameter->min_val_ = activation_parameter->max_val_;
  }
  bool has_min_const = true;
  bool has_max_const = true;
  if (input_tensors_.size() > kClipInputSizeOne) {
    has_min_const = input_tensors_.at(kClipInputSizeOne)->IsConst();
  }
  if (input_tensors_.size() > kClipInputSizeTwo) {
    has_max_const = input_tensors_.at(kClipInputSizeTwo)->IsConst();
  }
  if (!has_min_const && !has_max_const) {
    code->CodeFunction("DynamicHardTanh", input_tensor_, count, output_tensor_, input_tensors_.at(kClipInputSizeOne),
                       input_tensors_.at(kClipInputSizeTwo));
  } else if (!has_min_const) {
    code->CodeFunction("DynamicHardTanh", input_tensor_, count, output_tensor_, input_tensors_.at(kClipInputSizeOne),
                       activation_parameter->max_val_);
  } else if (!has_max_const) {
    code->CodeFunction("DynamicHardTanh", input_tensor_, count, output_tensor_, activation_parameter->min_val_,
                       input_tensors_.at(kClipInputSizeTwo));
  } else {
    code->CodeFunction("HardTanh", input_tensor_, count, output_tensor_, activation_parameter->min_val_,
                       activation_parameter->max_val_);
  }
}

void ActivationFP32Coder::CodeSigmoid(NNaclFp32Serializer *code, int count) {
  const std::string math_fn = Configurator::GetInstance()->math_lib_symbol();
  const std::string &math_header = Configurator::GetInstance()->math_lib_header();
  if (Configurator::GetInstance()->micro_minimal() && math_fn != "expf") {
    std::string output_str = allocator_->GetRuntimeAddr(output_tensor_);
    std::string input_str = allocator_->GetRuntimeAddr(input_tensor_);
    // Emit the prototype (expf signature) right next to the call:
    // without it the C compiler assumes implicit int and the float
    // return is reinterpreted - one line, zero runtime cost.
    *code << (math_header.empty() ? "    extern float " + math_fn + "(float);\n"
                                  : "    #include \"" + math_header + "\"\n")
          << "    for (int i = 0; i < " << count << "; i++) {\n"
          << "      (" << output_str << ")[i] = 1.0f / (1.0f + " << math_fn << "(-(" << input_str << ")[i]));\n"
          << "    }\n";
  } else {
    code->CodeFunction("Sigmoid", input_tensor_, count, output_tensor_);
  }
}

int ActivationFP32Coder::AllocationOperator(NNaclFp32Serializer *code, ActivationParameter *activation_parameter) {
  int count = input_tensor_->ElementsNum();
  switch (activation_parameter->type_) {
    case schema::ActivationType_RELU:
      code->CodeFunction("Fp32Relu", input_tensor_, count, output_tensor_);
      break;
    case schema::ActivationType_RELU6:
      code->CodeFunction("Fp32Relu6", input_tensor_, count, output_tensor_);
      break;
    case schema::ActivationType_LEAKY_RELU:
      code->CodeFunction("LRelu", input_tensor_, count, output_tensor_, activation_parameter->alpha_);
      break;
    case schema::ActivationType_SIGMOID:
      if (!support_parallel_) {
        CodeSigmoid(code, count);
      } else {
        code->CodeStruct("activation_param", *activation_parameter);
        code->CodeBaseStruct("ActivationFp32Args", kRunArgs, input_tensor_, count, output_tensor_, 0.0f,
                             "&activation_param");
        code->CodeFunction(kParallelLaunch, "DoSigmoid", kRunArgsAddr, "activation_param.op_parameter_.thread_num_");
      }
      break;
    case schema::ActivationType_TANH:
      code->CodeFunction("Tanh", input_tensor_, count, output_tensor_);
      break;
    case schema::ActivationType_GELU:
      code->CodeFunction("Gelu", input_tensor_, count, output_tensor_, activation_parameter->approximate_);
      break;
    case schema::ActivationType_HSWISH:
      code->CodeFunction("HSwish", input_tensor_, count, output_tensor_);
      break;
    case schema::ActivationType_SWISH:
      // alpha == 0 means the graph carries no explicit ONNX Swish alpha; keep the standard SiLU path.
      if (activation_parameter->alpha_ == 0.0f || activation_parameter->alpha_ == 1.0f) {
        code->CodeFunction("Swish", input_tensor_, count, output_tensor_);
      } else {
        code->CodeFunction("SwishWithAlpha", input_tensor_, count, activation_parameter->alpha_, output_tensor_);
      }
      break;
    case schema::ActivationType_HSIGMOID:
      code->CodeFunction("HSigmoid", input_tensor_, count, output_tensor_, activation_parameter->alpha_,
                         activation_parameter->beta_);
      break;
    case schema::ActivationType_ELU:
      code->CodeFunction("Elu", input_tensor_, count, output_tensor_, activation_parameter->alpha_);
      break;
    case schema::ActivationType_CELU:
      code->CodeFunction("Celu", input_tensor_, count, output_tensor_, activation_parameter->alpha_);
      break;
    case schema::ActivationType_HARD_TANH:
      HardTanhCode(code, activation_parameter);
      break;
    default:
      return RET_ERROR;
  }
  return RET_OK;
}

int ActivationFP32Coder::DoCode(CoderContext *const context) {
  auto *activation_parameter = reinterpret_cast<ActivationParameter *>(parameter_);
  MS_CHECK_PTR(activation_parameter);
  if (CollectFiles(context) != RET_OK) {
    MS_LOG(ERROR) << "CollectFile is failed";
    return RET_ERROR;
  }
  NNaclFp32Serializer code;

  if (AllocationOperator(&code, activation_parameter) != RET_OK) {
    MS_LOG(ERROR) << "AllocationOperator is failed";
    return RET_ERROR;
  }

  MS_LOG(DEBUG) << "ActivationFP32Code has been called";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Activation, CPUOpCoderCreator<ActivationFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
