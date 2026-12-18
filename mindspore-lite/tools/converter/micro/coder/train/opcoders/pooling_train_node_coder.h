/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License (version 2.0)
 */
#ifndef TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_POOLING_TRAIN_NODE_CODER_H
#define TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_POOLING_TRAIN_NODE_CODER_H

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
class PoolingTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro

#endif  // TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_POOLING_TRAIN_NODE_CODER_H
