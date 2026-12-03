/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/reshape_train_node_coder.h"
#include <string>
#include "include/errorcode.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int ReshapeTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto primitive_type = static_cast<schema::PrimitiveType>(context.node.primitive_type);
  const std::string owner =
    "FP32 " + std::string(schema::EnumNamePrimitiveType(primitive_type)) + " backward " + context.node.name;
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && !forward->inputs.empty() && forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << owner << " requires a data input and one forward output.";
    return RET_ERROR;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1 &&
        context.node.output_tensor_ids.size() == 1 &&
        context.node.output_tensor_ids.front() == forward->inputs.front())) {
    MS_LOG(ERROR) << owner << " requires one position-matched dy and dx.";
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, owner), "check shape-only input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, owner), "check shape-only output failed.");
  if (!(input->tensor->ElementsNum() == output->tensor->ElementsNum())) {
    MS_LOG(ERROR) << owner << " requires equal input/output element counts.";
    return RET_NOT_SUPPORT;
  }
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size() &&
        dy->bytes > 0 && dy->bytes == dx->bytes)) {
    MS_LOG(ERROR) << owner << " gradient sizes do not match forward tensors.";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int ReshapeTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto *object = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  if (!(object != nullptr && object->bytes > 0)) {
    MS_LOG(ERROR) << "Shape-only FP32 backward gradient object is empty: " << context.node.name;
    return RET_ERROR;
  }
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  if (!(!dy_addr.empty() && !dx_addr.empty())) {
    MS_LOG(ERROR) << "Shape-only FP32 backward has an empty generated address: " << context.node.name;
    return RET_ERROR;
  }
  Collect(coder_context, {"nnacl_c/fp32_grad/reshape_grad_fp32.h"}, {"reshape_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("ReshapeGradFp32", dy_addr, dx_addr, object->bytes);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
