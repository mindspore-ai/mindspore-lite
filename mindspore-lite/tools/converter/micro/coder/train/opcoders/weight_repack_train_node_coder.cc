/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/weight_repack_train_node_coder.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int WeightRepackTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(!context.node.control_predecessors.empty(), RET_ERROR,
                    "WeightRepack requires optimizer control predecessors.");
  return RET_OK;
}

int WeightRepackTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunctionWithCheck("RepackTrainWeight" + std::to_string(coder_context->GetCurModelIndex()));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
