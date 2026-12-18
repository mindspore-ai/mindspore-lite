/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/activation_train_node_coder.h"
#include <cmath>
#include "include/errorcode.h"
#include "nnacl_c/activation_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
// Backward needs the forward input value to pick the branch, so every supported
// subtype must have a kernel that consumes x and the incoming dy.
bool IsSupportedActivationType(int type) {
  return type == schema::ActivationType_RELU || type == schema::ActivationType_LEAKY_RELU;
}

const char *ActivationTypeName(int type) {
  switch (type) {
    case schema::ActivationType_RELU:
      return "ReLU";
    case schema::ActivationType_LEAKY_RELU:
      return "LeakyReLU";
    default:
      return "unsupported";
  }
}
}  // namespace

int ActivationTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(context.node.forward_node != nullptr && context.node.forward_node->inputs.size() == 1 &&
                      context.node.forward_node->outputs.size() == 1 && context.node.input_grad_ids.size() == 1 &&
                      context.node.output_grad_ids.size() == 1,
                    RET_ERROR, "Activation backward requires one dy and one dx.");
  const auto *parameter = reinterpret_cast<ActivationParameter *>(context.node.forward_node->op_coder->get_parameter());
  if (!(parameter != nullptr && IsSupportedActivationType(parameter->type_))) {
    MS_LOG(ERROR) << "FP32 Activation backward supports ReLU and LeakyReLU: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (parameter->type_ == schema::ActivationType_LEAKY_RELU && !std::isfinite(parameter->alpha_)) {
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(context.graph, context.node.forward_node->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, context.node.forward_node->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check Activation input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Activation output failed.");
  if (!(input->tensor->shape() == output->tensor->shape())) {
    MS_LOG(ERROR) << "Activation backward input/output shapes do not match: " << context.node.name;
    return RET_ERROR;
  }
  return RET_OK;
}

int ActivationTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_addr = context.addresses.ForwardAddr(forward.inputs.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!input_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "Activation backward has an empty generated address.");
  const int elements = context.graph.forward_tensors.at(forward.inputs.front()).tensor->ElementsNum();
  auto *parameter = reinterpret_cast<ActivationParameter *>(forward.op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "Activation backward has no parameter: " << context.node.name;
    return RET_ERROR;
  }
  Collect(coder_context, {"nnacl_c/fp32_grad/activation_grad_fp32.h"}, {"activation_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  // Both kernels take (dy, x, length, dx); LeakyReLU additionally needs the negative slope.
  switch (parameter->type_) {
    case schema::ActivationType_RELU:
      code.CodeFunction("ReluGrad", dy_addr, input_addr, elements, dx_addr);
      break;
    case schema::ActivationType_LEAKY_RELU:
      code.CodeFunction("LReluGrad", dy_addr, input_addr, elements, dx_addr, FloatLiteral(parameter->alpha_));
      break;
    default:
      MS_LOG(ERROR) << "unsupported FP32 Activation backward type: " << ActivationTypeName(parameter->type_)
                    << ", node=" << context.node.name;
      return RET_NOT_SUPPORT;
  }
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
