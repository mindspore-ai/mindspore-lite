/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_activation_train_node_coder.h"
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
constexpr size_t kSingleTensorCount = 1;

// Backward needs the forward input value to pick the branch, so every supported
// subtype must have a kernel that consumes x and the incoming dy.
bool IsSupportedQasActivationType(int type) {
  return type == schema::ActivationType_RELU || type == schema::ActivationType_LEAKY_RELU;
}
}  // namespace

int QasActivationTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->inputs.size() == kSingleTensorCount &&
                      forward->outputs.size() == kSingleTensorCount &&
                      context.node.input_grad_ids.size() == kSingleTensorCount &&
                      context.node.output_grad_ids.size() == kSingleTensorCount,
                    RET_ERROR, "QAS Activation backward requires one input, output, dy and dx.");
  const auto *parameter =
    static_cast<const ActivationParameter *>(static_cast<const void *>(forward->op_coder->get_parameter()));
  if (!(parameter != nullptr && IsSupportedQasActivationType(parameter->type_))) {
    MS_LOG(ERROR) << "QAS Activation backward supports only ReLU and LeakyReLU: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (parameter->type_ == schema::ActivationType_LEAKY_RELU && !std::isfinite(parameter->alpha_)) {
    MS_LOG(ERROR) << "Invalid LeakyReLU slope for " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "QAS ReLU tensor is nullptr.");
  if (!(input->tensor->data_type() == kNumberTypeInt8 && output->tensor->data_type() == kNumberTypeInt8 &&
        input->tensor->shape() == output->tensor->shape())) {
    MS_LOG(ERROR) << "QAS ReLU requires equal-shape INT8 input and output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty() && !output->tensor->quant_params().empty(), RET_ERROR,
                    "QAS ReLU requires input and output quantization parameters.");
  return RET_OK;
}

int QasActivationTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *parameter =
    static_cast<const ActivationParameter *>(static_cast<const void *>(forward.op_coder->get_parameter()));
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_ERROR, "QAS Activation backward has no parameter.");
  const auto *input = context.graph.forward_tensors.at(forward.inputs.front()).tensor;
  const auto *output = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  const float input_scale = static_cast<float>(input->quant_params().front().scale);
  const float output_scale = static_cast<float>(output->quant_params().front().scale);
  MS_CHECK_TRUE_MSG(input_scale > 0.0f && output_scale > 0.0f, RET_ERROR, "QAS ReLU scale must be positive.");
  const auto input_addr = context.addresses.ForwardAddr(forward.inputs.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!input_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "QAS ReLU backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/int8_grad/activation_grad_int8.h"}, {"activation_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  // Both kernels take (dy, x, dx, length, zp_in, s_in/s_out); the gradient
  // buffers hold s_T * real_grad, so crossing the node multiplies s_in/s_out.
  // The mask branch mirrors the forward kernels: x_q <= zp_in takes the
  // negative-slope (LeakyReLU) or zero (ReLU) branch.
  switch (parameter->type_) {
    case schema::ActivationType_RELU:
      code.CodeFunction("ReluGradInt8", dy_addr, input_addr, dx_addr, input->ElementsNum(),
                        input->quant_params().front().zeroPoint, FloatLiteral(input_scale / output_scale));
      break;
    case schema::ActivationType_LEAKY_RELU:
      code.CodeFunction("LReluGradInt8", dy_addr, input_addr, dx_addr, input->ElementsNum(),
                        input->quant_params().front().zeroPoint, FloatLiteral(input_scale / output_scale),
                        FloatLiteral(parameter->alpha_));
      break;
    default:
      MS_LOG(ERROR) << "unsupported QAS Activation backward type: " << parameter->type_
                    << ", node=" << context.node.name;
      return RET_NOT_SUPPORT;
  }
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
