/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/loss_train_node_coder.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/synthetic/synthetic_loss_base_coder.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int LossTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(context.node.input_grad_ids.empty(), RET_ERROR, "loss node must not consume a gradient.");
  MS_CHECK_TRUE_MSG(context.node.output_grad_ids.size() == 1, RET_ERROR,
                    "loss node must produce exactly one loss-seed gradient.");
  MS_CHECK_TRUE_MSG(context.node.op_coder != nullptr, RET_NULL_PTR, "synthetic loss coder is nullptr.");
  const auto loss_type = context.train_param.loss;
  MS_CHECK_TRUE_MSG(loss_type == LossType::kSoftmaxCrossEntropy || loss_type == LossType::kMeanSquaredError ||
                      loss_type == LossType::kCrossEntropy || loss_type == LossType::kNLLLoss ||
                      loss_type == LossType::kBCEWithLogits,
                    RET_NOT_SUPPORT, "unsupported FP32 synthetic loss.");
  return RET_OK;
}

int LossTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  auto *loss_coder = dynamic_cast<SyntheticLossBaseCoder *>(context.node.op_coder);
  MS_CHECK_TRUE_MSG(loss_coder != nullptr, RET_NOT_SUPPORT,
                    "TrainingGraph loss node requires a SyntheticLossBaseCoder.");
  const auto loss_seed_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!loss_seed_addr.empty(), RET_ERROR, "loss-seed gradient address is empty.");
  const auto before = coder_context->code_blocks().size();
  MS_CHECK_RET_CODE(loss_coder->DoCodeWithGradient(coder_context, loss_seed_addr), "emit TrainingGraph loss failed.");
  auto blocks = coder_context->code_blocks();
  MS_CHECK_TRUE_MSG(blocks.size() == before + 1, RET_ERROR, "loss coder must append exactly one code block.");
  blocks.back() = TrainNodeTag(context.node) + blocks.back();
  coder_context->set_code_blocks(blocks);
  return RET_OK;
}
}  // namespace mindspore::lite::micro
