/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_CONV3D_TRAIN_NODE_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_CONV3D_TRAIN_NODE_CODER_H_

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
// FP32 backward code generation for Conv3D.
//
// Registry key: (TrainNodeKind::kBackward, schema::PrimitiveType_Custom, "Conv3D"). Conv3D is
// a built-in custom operator on the lite graph, so its node_type_ is always
// PrimitiveType_Custom and the type name is required to distinguish it from other custom
// operators (see training_backend_registry.h).
//
// Emits up to three optional gradient calls, each guarded by its own null check:
//   dX  memset then scatter-add (Conv3DGradInputFp32)
//   dW  gather over the full filter domain, assigned (Conv3DGradFilterFp32)
//   dB  gather over the full oc domain, assigned (Conv3DGradBiasFp32)
// The layout comes from Conv3DParameter::format (0=NCDHW, 1=NDHWC); both layouts share the
// same kernel entry points.
class Conv3DTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_CONV3D_TRAIN_NODE_CODER_H_
