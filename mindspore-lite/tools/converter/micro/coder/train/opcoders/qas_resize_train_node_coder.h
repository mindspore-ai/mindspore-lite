/** Copyright 2026 Huawei Technologies Co., Ltd */
#ifndef MINDSPORE_LITE_MICRO_QAS_RESIZE_TRAIN_NODE_CODER_H_
#define MINDSPORE_LITE_MICRO_QAS_RESIZE_TRAIN_NODE_CODER_H_
#include "tools/converter/micro/coder/train/train_node_coder.h"
namespace mindspore::lite::micro {
class QasResizeTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &) const override;
  int DoCode(const TrainNodeCodegenContext &, CoderContext *) const override;
};
}  // namespace mindspore::lite::micro
#endif
