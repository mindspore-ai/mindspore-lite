/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_SHAPE_TRAIN_NODE_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_SHAPE_TRAIN_NODE_CODER_H_
#include "tools/converter/micro/coder/train/train_node_coder.h"
namespace mindspore::lite::micro {
class QasShapeTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
class QasTransposeTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro
#endif
