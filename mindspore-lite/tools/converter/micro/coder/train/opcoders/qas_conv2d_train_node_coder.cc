/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_conv2d_train_node_coder.h"

#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/conv_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kConvInputCount = 3;
constexpr size_t kConvOutputCount = 1;
constexpr size_t kConvInputIndex = 0;
constexpr size_t kConvWeightIndex = 1;
constexpr size_t kConvBiasIndex = 2;
constexpr size_t kConvInputChannelDimension = 3;
constexpr size_t kConvTensorRank = 4;
constexpr int kSupportedGroupCount = 1;
constexpr int kSupportedKernelSize = 3;
constexpr size_t kPerTensorQuantParamCount = 1;
constexpr int kReluEnabled = 1;
constexpr int kReluDisabled = 0;
}  // namespace

int QasConv2DTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() == kConvInputCount &&
        forward->outputs.size() == kConvOutputCount)) {
    MS_LOG(ERROR) << "QAS Conv2D currently requires input, weight, bias and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(context.node.input_grad_ids.size() == kConvOutputCount, RET_ERROR,
                    "QAS Conv2D requires one output gradient.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.at(kConvInputIndex));
  const auto *weight = ForwardTensorOf(context.graph, forward->inputs.at(kConvWeightIndex));
  const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kConvBiasIndex));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && weight != nullptr && bias != nullptr && output != nullptr, RET_NULL_PTR,
                    "QAS Conv2D tensor is nullptr.");
  if (!(input->tensor->data_type() == kNumberTypeInt8 && weight->tensor->data_type() == kNumberTypeInt8 &&
        bias->tensor->data_type() == kNumberTypeInt32 && output->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Conv2D requires INT8 input/weight/output and INT32 bias: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(input->tensor->shape().size() == kConvTensorRank && weight->tensor->shape().size() == kConvTensorRank &&
        output->tensor->shape().size() == kConvTensorRank)) {
    MS_LOG(ERROR) << "QAS Conv2D requires rank-4 tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *parameter =
    static_cast<const ConvParameter *>(static_cast<const void *>(forward->op_coder->get_parameter()));
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Conv2D parameter is nullptr.");
  if (!(parameter->group_ == kSupportedGroupCount && parameter->kernel_h_ == kSupportedKernelSize &&
        parameter->kernel_w_ == kSupportedKernelSize &&
        (parameter->act_type_ == ActType_No || parameter->act_type_ == ActType_Relu))) {
    MS_LOG(ERROR) << "QAS Conv2D supports group=1, 3x3 and no/ReLU activation: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(weight->tensor->shape().at(kConvInputIndex) == parameter->output_channel_ &&
        weight->tensor->shape().at(kConvWeightIndex) == parameter->kernel_h_ &&
        weight->tensor->shape().at(kConvBiasIndex) == parameter->kernel_w_ &&
        weight->tensor->shape().at(kConvInputChannelDimension) == parameter->input_channel_ &&
        bias->tensor->ElementsNum() == parameter->output_channel_)) {
    MS_LOG(ERROR) << "QAS Conv2D canonical weight must be OHWI and bias must match output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty() && !weight->tensor->quant_params().empty() &&
                      !bias->tensor->quant_params().empty() && !output->tensor->quant_params().empty(),
                    RET_ERROR, "QAS Conv2D requires quantization parameters.");
  const auto weight_quant_count = weight->tensor->quant_params().size();
  if (!(weight_quant_count == kPerTensorQuantParamCount ||
        weight_quant_count == static_cast<size_t>(parameter->output_channel_))) {
    MS_LOG(ERROR) << "QAS Conv2D weight quantization must be per-tensor or "
                     "per-output-channel.";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int QasConv2DTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.at(kConvInputIndex);
  const auto weight_id = forward.inputs.at(kConvWeightIndex);
  const auto bias_id = forward.inputs.at(kConvBiasIndex);
  const auto output_id = forward.outputs.front();
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  const auto *weight = context.graph.forward_tensors.at(weight_id).tensor;
  const auto *output = context.graph.forward_tensors.at(output_id).tensor;
  const auto *parameter =
    static_cast<const ConvParameter *>(static_cast<const void *>(forward.op_coder->get_parameter()));
  const float input_scale = static_cast<float>(input->quant_params().front().scale);
  const float output_scale = static_cast<float>(output->quant_params().front().scale);
  MS_CHECK_TRUE_MSG(input_scale > 0.0f && output_scale > 0.0f, RET_ERROR, "QAS Conv2D scale must be positive.");
  std::vector<float> effective_scale(parameter->output_channel_);
  const auto &weight_quant = weight->quant_params();
  for (int out = 0; out < parameter->output_channel_; ++out) {
    const auto &quant = weight_quant.at(weight_quant.size() == kPerTensorQuantParamCount ? kConvInputIndex : out);
    MS_CHECK_TRUE_MSG(quant.scale > 0.0 && quant.zeroPoint == 0, RET_NOT_SUPPORT,
                      "QAS Conv2D requires positive-scale symmetric weight quantization.");
    effective_scale[out] = input_scale * static_cast<float>(quant.scale) / output_scale;
  }
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  const auto db_id = OutputGradForTensor(context.node, bias_id);
  MS_CHECK_TRUE_MSG(dw_id != kInvalidGradTensorId && db_id != kInvalidGradTensorId, RET_ERROR,
                    "QAS Conv2D trainable parameter gradient is missing.");
  const std::string dx_addr = dx_id == kInvalidGradTensorId ? "NULL" : context.addresses.GradAddr(dx_id);
  const auto dw_addr = context.addresses.GradAddr(dw_id);
  const auto db_addr = context.addresses.GradAddr(db_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto input_addr = context.addresses.ForwardAddr(input_id);
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  const auto output_addr = context.addresses.ForwardAddr(output_id);
  MS_CHECK_TRUE_MSG(!dw_addr.empty() && !db_addr.empty() && !dy_addr.empty() && !input_addr.empty() &&
                      !weight_addr.empty() && !output_addr.empty(),
                    RET_ERROR, "QAS Conv2D backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/int8_grad/convolution_grad_int8.h", "nnacl_c/conv_parameter.h"},
          {"convolution_grad_int8.c"});
  nnacl::NNaclInt8Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto scale_name = "qas_conv_effective_scale_" + suffix;
  const auto parameter_name = "qas_conv_parameter_" + suffix;
  code.CodeArray(scale_name, effective_scale.data(), parameter->output_channel_);
  code.CodeStruct(parameter_name, *parameter);
  code.CodeFunction("Conv2DGradInt8", dy_addr, input_addr, weight_addr, output_addr, "&" + parameter_name, scale_name,
                    input->quant_params().front().zeroPoint, output->quant_params().front().zeroPoint,
                    parameter->act_type_ == ActType_Relu ? kReluEnabled : kReluDisabled, dx_addr, dw_addr, db_addr);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
