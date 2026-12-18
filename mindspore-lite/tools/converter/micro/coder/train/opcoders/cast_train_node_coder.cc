/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/cast_train_node_coder.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int CastTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && !forward->inputs.empty() && forward->outputs.size() == 1 &&
                      context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1 &&
                      context.node.output_tensor_ids.size() == 1 &&
                      context.node.output_tensor_ids.front() == forward->inputs.front(),
                    RET_ERROR, "FP32 Cast identity backward requires one data input, output, dy and dx.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check Cast input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Cast output failed.");
  MS_CHECK_TRUE_MSG(input->tensor->shape() == output->tensor->shape(), RET_NOT_SUPPORT,
                    "FP32 Cast identity backward requires equal shapes.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() &&
                      dx->bytes == input->tensor->Size() && dy->bytes == dx->bytes,
                    RET_NOT_SUPPORT, "FP32 Cast identity gradients do not match forward tensors.");
  return RET_OK;
}

int CastTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto *object = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(object != nullptr && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "FP32 Cast identity backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/fp32_grad/reshape_grad_fp32.h"}, {"reshape_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("ReshapeGradFp32", dy_addr, dx_addr, object->bytes);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
