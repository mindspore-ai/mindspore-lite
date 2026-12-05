/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/optimizer_train_node_coder.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int OptimizerTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(context.train_param.optimizer == OptimizerType::kSgdWithMomentum, RET_NOT_SUPPORT,
                    "only SGD with momentum is supported.");
  MS_CHECK_TRUE_MSG(context.train_param.learning_rate >= 0.0f && context.train_param.momentum >= 0.0f, RET_ERROR,
                    "SGD learning rate and momentum must be non-negative.");
  MS_CHECK_TRUE_MSG(context.node.input_tensor_ids.size() == 1 && context.node.input_grad_ids.size() == 1, RET_ERROR,
                    "optimizer node requires one weight and one gradient.");
  const auto *weight = ForwardTensorOf(context.graph, context.node.input_tensor_ids.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(weight, context.node.name), "check optimizer weight failed.");
  const auto *grad = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *state =
    context.memory_plan.GetOptimizerStateObject(context.node.input_tensor_ids.front(), OptimizerStateRole::kMomentum);
  MS_CHECK_TRUE_MSG(grad != nullptr && state != nullptr && grad->bytes == weight->tensor->Size() &&
                      state->bytes == weight->tensor->Size(),
                    RET_ERROR, "optimizer weight, gradient and momentum sizes do not match.");
  return RET_OK;
}

int OptimizerTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto weight_id = context.node.input_tensor_ids.front();
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  const auto grad_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto momentum_addr = context.addresses.OptimizerStateAddr(weight_id, OptimizerStateRole::kMomentum);
  MS_CHECK_TRUE_MSG(!weight_addr.empty() && !grad_addr.empty() && !momentum_addr.empty(), RET_ERROR,
                    "optimizer has an empty generated address.");
  const int elements = context.graph.forward_tensors.at(weight_id).tensor->ElementsNum();
  Collect(coder_context, {"nnacl_c/fp32_grad/sgd_momentum_fp32.h"}, {"sgd_momentum_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("SgdMomentumFp32", weight_addr, grad_addr, momentum_addr, elements,
                    FloatLiteral(context.train_param.learning_rate), FloatLiteral(context.train_param.momentum));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
