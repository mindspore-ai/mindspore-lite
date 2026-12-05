/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_quant_dtype_cast_train_node_coder.h"
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"
namespace mindspore::lite::micro {
namespace {
constexpr size_t kSingleOutputCount = 1;
}  // namespace

int QasQuantDTypeCastTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && !forward->inputs.empty() && forward->outputs.size() == kSingleOutputCount,
                    RET_NOT_SUPPORT, "QAS QuantDTypeCast requires a data input and one output.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "QAS QuantDTypeCast tensor is nullptr.");
  if (!(input->tensor->data_type() == kNumberTypeInt8 && output->tensor->data_type() == kNumberTypeFloat32)) {
    MS_LOG(ERROR) << "QAS backward only supports INT8 to FP32 dequantization: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty(), RET_ERROR, "QAS dequantization input has no quant param.");
  return RET_OK;
}
int QasQuantDTypeCastTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.front();
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "QAS QuantDTypeCast has no input gradient.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR, "QAS QuantDTypeCast gradient address is empty.");
  Collect(coder_context, {"nnacl_c/int8_grad/quant_dtype_cast_grad_int8.h"}, {"quant_dtype_cast_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("QuantDTypeCastGradInt8", dy_addr, dx_addr, input->ElementsNum(),
                    FloatLiteral(static_cast<float>(input->quant_params().front().scale)));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
