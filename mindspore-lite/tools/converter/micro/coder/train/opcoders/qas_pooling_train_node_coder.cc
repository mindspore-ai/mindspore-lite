/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_pooling_train_node_coder.h"
#include "include/errorcode.h"
#include "nnacl_c/kernel/pooling.h"
#include "nnacl_c/pooling_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kSingleTensorCount = 1;
constexpr size_t kNhwcTensorRank = 4;

PoolingComputeParam PoolCompute(const Tensor &input, const Tensor &output, const PoolingParameter &parameter) {
  PoolingComputeParam compute{};
  compute.input_batch_ = input.Batch();
  compute.input_channel_ = input.Channel();
  compute.input_h_ = input.Height();
  compute.input_w_ = input.Width();
  compute.output_batch_ = output.Batch();
  compute.output_channel_ = output.Channel();
  compute.output_h_ = output.Height();
  compute.output_w_ = output.Width();
  compute.window_h_ = parameter.window_h_;
  compute.window_w_ = parameter.window_w_;
  return compute;
}
}  // namespace

int QasPoolingTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->inputs.size() == kSingleTensorCount &&
                      forward->outputs.size() == kSingleTensorCount &&
                      context.node.input_grad_ids.size() == kSingleTensorCount &&
                      context.node.output_grad_ids.size() == kSingleTensorCount,
                    RET_ERROR, "QAS MaxPool backward requires one input, output, dy and dx.");
  const auto *parameter =
    static_cast<const PoolingParameter *>(static_cast<const void *>(forward->op_coder->get_parameter()));
  if (!(parameter != nullptr && parameter->pool_mode_ == PoolMode_MaxPool)) {
    MS_LOG(ERROR) << "QAS pooling backward supports only MaxPool: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "QAS MaxPool tensor is nullptr.");
  if (!(input->tensor->data_type() == kNumberTypeInt8 && output->tensor->data_type() == kNumberTypeInt8 &&
        input->tensor->shape().size() == kNhwcTensorRank && output->tensor->shape().size() == kNhwcTensorRank)) {
    MS_LOG(ERROR) << "QAS MaxPool requires rank-4 INT8 NHWC tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty() && !output->tensor->quant_params().empty(), RET_ERROR,
                    "QAS MaxPool requires input and output quantization parameters.");
  return RET_OK;
}

int QasPoolingTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input = context.graph.forward_tensors.at(forward.inputs.front()).tensor;
  const auto *output = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  const auto *parameter =
    static_cast<const PoolingParameter *>(static_cast<const void *>(forward.op_coder->get_parameter()));
  auto compute = PoolCompute(*input, *output, *parameter);
  const float input_scale = static_cast<float>(input->quant_params().front().scale);
  const float output_scale = static_cast<float>(output->quant_params().front().scale);
  MS_CHECK_TRUE_MSG(input_scale > 0.0f && output_scale > 0.0f, RET_ERROR, "QAS MaxPool scale must be positive.");
  const auto input_addr = context.addresses.ForwardAddr(forward.inputs.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!input_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "QAS MaxPool backward has an empty generated address.");
  Collect(coder_context,
          {"nnacl_c/int8_grad/pooling_grad_int8.h", "nnacl_c/kernel/pooling.h", "nnacl_c/pooling_parameter.h"},
          {"pooling_grad_int8.c"});
  nnacl::NNaclInt8Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto parameter_name = "qas_pool_parameter_" + suffix;
  const auto compute_name = "qas_pool_compute_" + suffix;
  code.CodeStruct(parameter_name, *parameter);
  code.CodeStruct(compute_name, compute);
  code.CodeFunction("MaxPoolGradInt8", dy_addr, input_addr, "&" + parameter_name, "&" + compute_name,
                    FloatLiteral(input_scale / output_scale), dx_addr);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
