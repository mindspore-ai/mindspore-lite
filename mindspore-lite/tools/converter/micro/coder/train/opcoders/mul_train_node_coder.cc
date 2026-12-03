/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/mul_train_node_coder.h"
#include <string>
#include "include/errorcode.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kBinaryInputCount = 2;
constexpr size_t kBinaryOutputGradCount = 2;
}  // namespace

int MulTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->inputs.size() == kBinaryInputCount && forward->outputs.size() == 1,
                    RET_ERROR, "Mul backward requires two inputs and one output.");
  MS_CHECK_TRUE_MSG(
    context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == kBinaryOutputGradCount, RET_ERROR,
    "Mul backward requires one dy and two dx gradients.");
  const auto *lhs = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *rhs = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(lhs, context.node.name), "check Mul lhs failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(rhs, context.node.name), "check Mul rhs failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Mul output failed.");
  if (!(lhs->tensor->shape() == rhs->tensor->shape() && lhs->tensor->shape() == output->tensor->shape())) {
    MS_LOG(ERROR) << "FP32 Mul backward does not support broadcast: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  auto *parameter = reinterpret_cast<ArithmeticParameter *>(forward->op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "Mul parameter is nullptr.");
  if (!(parameter->activation_type_ == ActType_No || parameter->activation_type_ == ActType_Relu)) {
    MS_LOG(ERROR) << "Mul backward only supports no activation or ReLU: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int MulTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  auto *parameter = reinterpret_cast<ArithmeticParameter *>(forward.op_coder->get_parameter());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx0_addr = context.addresses.GradAddr(context.node.output_grad_ids.at(0));
  const auto dx1_addr = context.addresses.GradAddr(context.node.output_grad_ids.at(1));
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx0_addr.empty() && !dx1_addr.empty(), RET_ERROR,
                    "Mul backward has an empty generated address.");
  const auto x0_addr = context.addresses.ForwardAddr(forward.inputs.at(0));
  const auto x1_addr = context.addresses.ForwardAddr(forward.inputs.at(1));
  MS_CHECK_TRUE_MSG(!x0_addr.empty() && !x1_addr.empty(), RET_ERROR, "Mul backward forward input address is empty.");
  std::string y_addr;
  if (parameter->activation_type_ == ActType_Relu) {
    y_addr = context.addresses.ForwardAddr(forward.outputs.front());
    MS_CHECK_TRUE_MSG(!y_addr.empty(), RET_ERROR, "Mul backward ReLU output address is empty.");
  }
  const int elements = context.graph.forward_tensors.at(forward.outputs.front()).tensor->ElementsNum();
  Collect(coder_context, {"nnacl_c/fp32_grad/mul_grad_fp32.h"}, {"mul_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("MulGradFp32", dy_addr, parameter->activation_type_ == ActType_Relu ? y_addr : "NULL", x0_addr,
                    x1_addr, dx0_addr, dx1_addr, elements, parameter->activation_type_ == ActType_Relu ? 1 : 0);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
