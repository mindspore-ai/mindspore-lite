/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/abs_train_node_coder.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int AbsTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->inputs.size() == 1 && forward->outputs.size() == 1, RET_ERROR,
                    "Abs backward requires one input and one output.");
  MS_CHECK_TRUE_MSG(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1, RET_ERROR,
                    "Abs backward requires one dy and one dx.");

  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check Abs input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Abs output failed.");
  MS_CHECK_TRUE_MSG(input->tensor->shape() == output->tensor->shape(), RET_ERROR,
                    "Abs backward input/output shapes do not match.");

  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(
    dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size(),
    RET_ERROR, "Abs backward gradient sizes do not match.");
  return RET_OK;
}

int AbsTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.front();

  const auto x_addr = context.addresses.ForwardAddr(input_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "Abs backward has no dx output.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);

  MS_CHECK_TRUE_MSG(!x_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "Abs backward has an empty generated address.");

  const auto elements = static_cast<size_t>(context.graph.forward_tensors.at(input_id).tensor->ElementsNum());

  Collect(coder_context, {"nnacl_c/fp32_grad/abs_grad_fp32.h"}, {"abs_grad_fp32.c"});

  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("AbsGradFp32", dy_addr, x_addr, dx_addr, elements);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
