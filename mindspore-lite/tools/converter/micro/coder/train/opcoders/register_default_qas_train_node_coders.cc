/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "include/errorcode.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/train/opcoders/gather_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/grad_accum_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/instance_norm_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/loss_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_activation_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/broadcast_to_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_add_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_concat_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_conv2d_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_conv3d_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_div_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_matmul_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_optimizer_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_pooling_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_quant_dtype_cast_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_reduce_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_resize_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_pow_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_shape_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/qas_slice_train_node_coder.h"
#include "tools/converter/micro/coder/train/opcoders/weight_repack_train_node_coder.h"
#include "tools/converter/micro/coder/train/qas_train_node_coder_registry.h"

namespace mindspore::lite::micro {
int RegisterDefaultQasTrainNodeCoders(QasTrainNodeCoderRegistry *registry) {
  MS_CHECK_TRUE_MSG(registry != nullptr, RET_NULL_PTR, "QAS TrainNodeCoder registry is nullptr.");
  MS_CHECK_RET_CODE(
    registry->Register(TrainNodeKind::kLoss, 0, []() { return std::make_unique<LossTrainNodeCoder>(); }),
    "register QAS loss coder failed.");
  MS_CHECK_RET_CODE(
    registry->Register(TrainNodeKind::kGradAccum, 0, []() { return std::make_unique<GradAccumTrainNodeCoder>(); }),
    "register QAS GradAccum coder failed.");
  MS_CHECK_RET_CODE(
    registry->Register(TrainNodeKind::kOptimizer, 0, []() { return std::make_unique<QasOptimizerTrainNodeCoder>(); }),
    "register QAS optimizer coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kWeightRepack, 0,
                                       []() { return std::make_unique<WeightRepackTrainNodeCoder>(); }),
                    "register QAS weight-repack coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_MatMulFusion,
                                       []() { return std::make_unique<QasMatMulTrainNodeCoder>(); }),
                    "register QAS MatMul backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_FullConnection,
                                       []() { return std::make_unique<QasMatMulTrainNodeCoder>(); }),
                    "register QAS FullConnection backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_QuantDTypeCast,
                                       []() { return std::make_unique<QasQuantDTypeCastTrainNodeCoder>(); }),
                    "register QAS QuantDTypeCast backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Activation,
                                       []() { return std::make_unique<QasActivationTrainNodeCoder>(); }),
                    "register QAS Activation backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_MaxPoolFusion,
                                       []() { return std::make_unique<QasPoolingTrainNodeCoder>(); }),
                    "register QAS MaxPool backward coder failed.");
  for (auto primitive : {schema::PrimitiveType_Reshape, schema::PrimitiveType_Flatten, schema::PrimitiveType_Squeeze,
                         schema::PrimitiveType_Unsqueeze}) {
    MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, primitive,
                                         []() { return std::make_unique<QasShapeTrainNodeCoder>(); }),
                      "register QAS shape-only backward coder failed.");
  }
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Transpose,
                                       []() { return std::make_unique<QasTransposeTrainNodeCoder>(); }),
                    "register QAS Transpose backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_StridedSlice,
                                       []() { return std::make_unique<QasStridedSliceTrainNodeCoder>(); }),
                    "register QAS StridedSlice backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_SliceFusion,
                                       []() { return std::make_unique<QasSliceTrainNodeCoder>(); }),
                    "register QAS Slice backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Gather,
                                       []() { return std::make_unique<GatherTrainNodeCoder>(); }),
                    "register QAS Gather backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Conv2DFusion,
                                       []() { return std::make_unique<QasConv2DTrainNodeCoder>(); }),
                    "register QAS Conv2D backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(
                      TrainNodeKind::kBackward, schema::PrimitiveType_Custom,
                      []() { return std::make_unique<QasConv3DTrainNodeCoder>(); }, "Conv3D"),
                    "register QAS Conv3D backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_ReduceFusion,
                                       []() { return std::make_unique<QasReduceTrainNodeCoder>(); }),
                    "register QAS Reduce backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Resize,
                                       []() { return std::make_unique<QasResizeTrainNodeCoder>(); }),
                    "register QAS Resize backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_PowFusion,
                                       []() { return std::make_unique<QasPowTrainNodeCoder>(); }),
                    "register QAS Pow backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_AddFusion,
                                       []() { return std::make_unique<QasAddTrainNodeCoder>(); }),
                    "register QAS Add backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_Concat,
                                       []() { return std::make_unique<QasConcatTrainNodeCoder>(); }),
                    "register QAS Concat backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_InstanceNorm,
                                       []() { return std::make_unique<QasInstanceNormTrainNodeCoder>(); }),
                    "register QAS InstanceNorm backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_BroadcastTo,
                                       []() { return std::make_unique<QasBroadcastToTrainNodeCoder>(); }),
                    "register QAS BroadcastTo backward coder failed.");
  MS_CHECK_RET_CODE(registry->Register(TrainNodeKind::kBackward, schema::PrimitiveType_DivFusion,
                                       []() { return std::make_unique<QasDivTrainNodeCoder>(); }),
                    "register QAS Div backward coder failed.");
  return RET_OK;
}
}  // namespace mindspore::lite::micro
