/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_INSTANCE_NORM_TRAIN_NODE_CODER_H
#define TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_INSTANCE_NORM_TRAIN_NODE_CODER_H

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
class InstanceNormTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};

class QasInstanceNormTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro
#endif  // TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_INSTANCE_NORM_TRAIN_NODE_CODER_H
