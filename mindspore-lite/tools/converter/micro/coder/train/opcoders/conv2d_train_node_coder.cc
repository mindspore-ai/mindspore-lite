/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/conv2d_train_node_coder.h"

#include <string>

#include "include/errorcode.h"
#include "nnacl_c/conv_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kConvInputCount = 2;
constexpr size_t kConvTensorRank = 4;

int CheckGradTensor(const TrainingGraph &graph, GradTensorId grad_id, const ForwardTensor *forward,
                    const std::string &owner, const std::string &grad_name) {
  if (!(grad_id < graph.grad_tensors.size())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " id is out of range.";
    return RET_ERROR;
  }
  const auto &grad = graph.grad_tensors.at(grad_id);
  if (!(forward != nullptr && forward->tensor != nullptr)) {
    MS_LOG(ERROR) << owner << " " << grad_name << " forward tensor is nullptr.";
    return RET_NULL_PTR;
  }
  if (!(grad.data_type == kNumberTypeFloat32)) {
    MS_LOG(ERROR) << owner << " only supports FP32 " << grad_name << ".";
    return RET_NOT_SUPPORT;
  }
  if (!(grad.shape == forward->tensor->shape())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " shape does not match " << forward->name << ".";
    return RET_NOT_SUPPORT;
  }
  if (!(grad.forward_tensor != nullptr && grad.forward_tensor->Size() == forward->tensor->Size())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " byte size does not match " << forward->name << ".";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int CheckConvOutputShape(const ConvParameter &param, const std::string &owner) {
  const int effective_kernel_h = (param.kernel_h_ - 1) * param.dilation_h_ + 1;
  const int effective_kernel_w = (param.kernel_w_ - 1) * param.dilation_w_ + 1;
  const int expected_h = (param.input_h_ + param.pad_u_ + param.pad_d_ - effective_kernel_h) / param.stride_h_ + 1;
  const int expected_w = (param.input_w_ + param.pad_l_ + param.pad_r_ - effective_kernel_w) / param.stride_w_ + 1;
  if (!(expected_h == param.output_h_ && expected_w == param.output_w_)) {
    MS_LOG(ERROR) << owner
                  << " convolution attributes do not produce the "
                     "declared output shape: expected=["
                  << expected_h << "," << expected_w << "], actual=[" << param.output_h_ << "," << param.output_w_
                  << "].";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int Conv2DTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward forward node or operator coder is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(forward->inputs.size() == kConvInputCount && forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports two inputs (x, "
                     "weight), no bias, and one output: "
                  << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward requires exactly one output gradient: " << context.node.name;
    return RET_ERROR;
  }

  const auto x_id = forward->inputs.at(0);
  const auto weight_id = forward->inputs.at(1);
  const auto y_id = forward->outputs.front();
  const auto *x = ForwardTensorOf(context.graph, x_id);
  const auto *weight = ForwardTensorOf(context.graph, weight_id);
  const auto *y = ForwardTensorOf(context.graph, y_id);
  MS_CHECK_RET_CODE(CheckFp32Tensor(x, context.node.name), "check Conv2D input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(weight, context.node.name), "check Conv2D weight failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(y, context.node.name), "check Conv2D output failed.");
  if (!(x->tensor->shape().size() == kConvTensorRank && weight->tensor->shape().size() == kConvTensorRank &&
        y->tensor->shape().size() == kConvTensorRank)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports static rank-4 internal tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }

  const auto *param = reinterpret_cast<const ConvParameter *>(forward->op_coder->get_parameter());
  if (!(param != nullptr)) {
    MS_LOG(ERROR) << "Conv2D parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (param->input_batch_ != 1 || param->output_batch_ != 1) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports batch=1: node=" << context.node.name
                  << ", input_batch=" << param->input_batch_ << ", output_batch=" << param->output_batch_;
    return RET_NOT_SUPPORT;
  }
  if (param->input_channel_ <= 0 || param->group_ != param->input_channel_ ||
      param->output_channel_ != param->input_channel_) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports depthwise-equivalent convolution with "
                     "group=input_channel=output_channel: node="
                  << context.node.name << ", group=" << param->group_ << ", input_channel=" << param->input_channel_
                  << ", output_channel=" << param->output_channel_;
    return RET_NOT_SUPPORT;
  }
  if (param->stride_h_ != 1 || param->stride_w_ != 1) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports stride=[1,1]: node=" << context.node.name << ", stride=["
                  << param->stride_h_ << "," << param->stride_w_ << "]";
    return RET_NOT_SUPPORT;
  }
  if (param->dilation_h_ != 1 || param->dilation_w_ != 1) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports dilation=[1,1]: node=" << context.node.name << ", dilation=["
                  << param->dilation_h_ << "," << param->dilation_w_ << "]";
    return RET_NOT_SUPPORT;
  }
  if (param->act_type_ != ActType_No) {
    MS_LOG(ERROR) << "FP32 Conv2D backward does not support fused activation: node=" << context.node.name
                  << ", act_type=" << param->act_type_;
    return RET_NOT_SUPPORT;
  }
  if (!(param->kernel_h_ > 0 && param->kernel_w_ > 0 && param->input_h_ > 0 && param->input_w_ > 0 &&
        param->output_h_ > 0 && param->output_w_ > 0)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward requires positive dimensions: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(x->tensor->Batch() == param->input_batch_ && x->tensor->Height() == param->input_h_ &&
        x->tensor->Width() == param->input_w_ && x->tensor->Channel() == param->input_channel_ &&
        y->tensor->Batch() == param->output_batch_ && y->tensor->Height() == param->output_h_ &&
        y->tensor->Width() == param->output_w_ && y->tensor->Channel() == param->output_channel_)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward tensor shapes do not match ConvParameter: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(weight->tensor->Batch() == param->output_channel_ && weight->tensor->Height() == param->kernel_h_ &&
        weight->tensor->Width() == param->kernel_w_ && weight->tensor->Channel() == 1)) {
    MS_LOG(ERROR) << "FP32 Conv2D backward only supports OHWI depthwise filters with I=1: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_RET_CODE(CheckConvOutputShape(*param, context.node.name), "check Conv2D output shape failed.");

  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  if (dx_id == kInvalidGradTensorId && dw_id == kInvalidGradTensorId) {
    MS_LOG(ERROR) << "FP32 Conv2D backward requires dX or dW: " << context.node.name;
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(CheckGradTensor(context.graph, context.node.input_grad_ids.front(), y, context.node.name, "dY"),
                    "check Conv2D dY failed.");
  if (dx_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dx_id, x, context.node.name, "dX"), "check Conv2D dX failed.");
  }
  if (dw_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dw_id, weight, context.node.name, "dW"),
                      "check Conv2D dW failed.");
  }
  return RET_OK;
}

int Conv2DTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto x_id = forward.inputs.at(0);
  const auto weight_id = forward.inputs.at(1);
  const auto *x = context.graph.forward_tensors.at(x_id).tensor;
  const auto *param = reinterpret_cast<const ConvParameter *>(forward.op_coder->get_parameter());
  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  const auto x_addr = context.addresses.ForwardAddr(x_id);
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  const auto dw_addr = OptionalGradAddr(context.addresses, dw_id);
  if (!(!x_addr.empty() && !weight_addr.empty() && !dy_addr.empty() && !dx_addr.empty() && !dw_addr.empty())) {
    MS_LOG(ERROR) << "FP32 Conv2D backward has an empty generated address: " << context.node.name;
    return RET_ERROR;
  }

  Collect(coder_context, {"nnacl_c/fp32_grad/convolution_grad_input.h", "nnacl_c/fp32_grad/convolution_grad_filter.h"},
          {"convolution_grad_input.c", "convolution_grad_filter.c"});
  nnacl::NNaclFp32Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeStruct("conv_grad_parameter", *param);
  if (dx_id != kInvalidGradTensorId) {
    code.CodeFunction("memset", dx_addr, "0", x->Size());
    code.CodeFunction("ConvDwInputGrad", dy_addr, weight_addr, dx_addr, 0, param->input_channel_,
                      "&conv_grad_parameter");
  }
  if (dw_id != kInvalidGradTensorId) {
    code.CodeFunction("ConvDwFilterGrad", x_addr, dy_addr, dw_addr, 0, param->kernel_h_ * param->kernel_w_,
                      "&conv_grad_parameter");
  }
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
