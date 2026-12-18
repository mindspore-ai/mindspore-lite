/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include <memory>

#include "include/errorcode.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/train/fp32_train_node_coder_registry.h"
#include "tools/converter/micro/coder/train/opcoders/adam_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/broadcast_to_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/cast_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/abs_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/activation_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/add_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/concat_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/div_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/conv2d_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/gather_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/conv3d_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/grad_accum_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/instance_norm_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/loss_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/lstm_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/matmul_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/mul_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/optimizer_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/pad_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/pooling_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/pow_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/reduce_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/resize_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/reshape_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/slice_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/strided_slice_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/sub_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/topk_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/transpose_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/weight_repack_train_node_coder.h"

namespace mindspore::lite::micro {
int RegisterDefaultFp32TrainNodeCoders(Fp32TrainNodeCoderRegistry *registry) {
  MS_CHECK_TRUE_MSG(registry != nullptr, RET_NULL_PTR, "FP32 TrainNodeCoder registry is nullptr.");
  MS_CHECK_RET_CODE(
    registry->Register(TrainNodeKind::kLoss, 0, []() { return std::make_unique<LossTrainNodeCoder>(); }),
    "register FP32 loss coder failed.");
  MS_CHECK_RET_CODE(
    registry->Register(TrainNodeKind::kGradAccum, 0, []() { return std::make_unique<GradAccumTrainNodeCoder>(); }),
    "register FP32 GradAccum coder failed.");
  MS_CHECK_RET_CODE(
    registry->Register(TrainNodeKind::kOptimizer, 0,
                       []() -> std::unique_ptr<TrainNodeCoder> {
                         if (Configurator::GetInstance()->train_param().optimizer == OptimizerType::kAdam) {
                           return std::make_unique<AdamTrainNodeCoder>();
                         }
                         return std::make_unique<OptimizerTrainNodeCoder>();
                       }),
    "register FP32 optimizer coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kWeightRepack, 0,
                                       []() { return std::make_unique<WeightRepackTrainNodeCoder>(); }),
                    "register FP32 weight-repack coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_MatMulFusion,
                                       []() { return std::make_unique<MatMulTrainNodeCoder>(); }),
                    "register FP32 MatMul backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_LSTM,
                                       []() { return std::make_unique<LSTMTrainNodeCoder>(); }),
                    "register FP32 LSTM backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_BroadcastTo,
                                       []() { return std::make_unique<BroadcastToTrainNodeCoder>(); }),
                    "register FP32 BroadcastTo backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Cast,
                                       []() { return std::make_unique<CastTrainNodeCoder>(); }),
                    "register FP32 Cast identity backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_InstanceNorm,
                                       []() { return std::make_unique<InstanceNormTrainNodeCoder>(); }),
                    "register FP32 InstanceNorm backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_FullConnection,
                                       []() { return std::make_unique<MatMulTrainNodeCoder>(); }),
                    "register FP32 FullConnection backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Conv2DFusion,
                                       []() { return std::make_unique<Conv2DTrainNodeCoder>(); }),
                    "register FP32 Conv2DFusion backward coder failed.");
  // Conv3D is a built-in custom operator (node_type_ == PrimitiveType_Custom), so the type
  // name "Conv3D" is required to distinguish it from other custom operators.
  MS_CHECK_RET_CODE(registry->Register(
                      TrainNodeKind::kBackward, schema::PrimitiveType_Custom,
                      []() { return std::make_unique<Conv3DTrainNodeCoder>(); }, "Conv3D"),
                    "register FP32 Conv3D backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_AddFusion,
                                       []() { return std::make_unique<AddTrainNodeCoder>(); }),
                    "register FP32 Add backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_SubFusion,
                                       []() { return std::make_unique<SubTrainNodeCoder>(); }),
                    "register FP32 Sub backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Abs,
                                       []() { return std::make_unique<AbsTrainNodeCoder>(); }),
                    "register FP32 Abs backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_MulFusion,
                                       []() { return std::make_unique<MulTrainNodeCoder>(); }),
                    "register FP32 Mul backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_DivFusion,
                                       []() { return std::make_unique<DivTrainNodeCoder>(); }),
                    "register FP32 Div backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Activation,
                                       []() { return std::make_unique<ActivationTrainNodeCoder>(); }),
                    "register FP32 Activation backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Reshape,
                                       []() { return std::make_unique<ReshapeTrainNodeCoder>(); }),
                    "register FP32 Reshape backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Flatten,
                                       []() { return std::make_unique<ReshapeTrainNodeCoder>(); }),
                    "register FP32 Flatten backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Squeeze,
                                       []() { return std::make_unique<ReshapeTrainNodeCoder>(); }),
                    "register FP32 Squeeze backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Unsqueeze,
                                       []() { return std::make_unique<ReshapeTrainNodeCoder>(); }),
                    "register FP32 Unsqueeze backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_StridedSlice,
                                       []() { return std::make_unique<StridedSliceTrainNodeCoder>(); }),
                    "register FP32 StridedSlice backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_SliceFusion,
                                       []() { return std::make_unique<SliceTrainNodeCoder>(); }),
                    "register FP32 Slice backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_PadFusion,
                                       []() { return std::make_unique<PadTrainNodeCoder>(); }),
                    "register FP32 Pad backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Concat,
                                       []() { return std::make_unique<ConcatTrainNodeCoder>(); }),
                    "register FP32 Concat backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Transpose,
                                       []() { return std::make_unique<TransposeTrainNodeCoder>(); }),
                    "register FP32 Transpose backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Gather,
                                       []() { return std::make_unique<GatherTrainNodeCoder>(); }),
                    "register FP32 Gather backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_ReduceFusion,
                                       []() { return std::make_unique<ReduceTrainNodeCoder>(); }),
                    "register FP32 Reduce backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Resize,
                                       []() { return std::make_unique<ResizeTrainNodeCoder>(); }),
                    "register FP32 Resize backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_PowFusion,
                                       []() { return std::make_unique<PowTrainNodeCoder>(); }),
                    "register FP32 Pow backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_TopKFusion,
                                       []() { return std::make_unique<TopKTrainNodeCoder>(); }),
                    "register FP32 TopK backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_MaxPoolFusion,
                                       []() { return std::make_unique<PoolingTrainNodeCoder>(); }),
                    "register FP32 MaxPool backward coder failed.");
  return RET_OK;
}
}  // namespace mindspore::lite::micro
