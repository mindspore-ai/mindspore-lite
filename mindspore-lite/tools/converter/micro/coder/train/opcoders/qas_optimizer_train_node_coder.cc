/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_optimizer_train_node_coder.h"

#include <limits>
#include <vector>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kSingleTensorCount = 1;
}  // namespace

int QasOptimizerTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(context.train_param.optimizer == OptimizerType::kSgdWithMomentum, RET_NOT_SUPPORT,
                    "QAS currently supports only SGD with momentum.");
  MS_CHECK_TRUE_MSG(context.node.input_tensor_ids.size() == kSingleTensorCount &&
                      context.node.input_grad_ids.size() == kSingleTensorCount,
                    RET_ERROR, "QAS optimizer requires one parameter and one gradient.");
  const auto *parameter = ForwardTensorOf(context.graph, context.node.input_tensor_ids.front());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS optimizer parameter is nullptr.");
  const auto type = parameter->tensor->data_type();
  if (!(type == kNumberTypeInt8 || type == kNumberTypeInt32)) {
    MS_LOG(ERROR) << "QAS optimizer supports only INT8 weights and INT32 biases: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(!parameter->tensor->quant_params().empty(), RET_ERROR,
                    "QAS optimizer parameter has no quantization parameters.");
  const auto elements = parameter->tensor->ElementsNum();
  const auto channels = parameter->tensor->quant_params().size();
  MS_CHECK_TRUE_MSG(elements > 0 && channels > 0 && elements % static_cast<int>(channels) == 0, RET_ERROR,
                    "QAS optimizer quantization channel count does not divide "
                    "parameter elements.");
  const auto *grad = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *state =
    context.memory_plan.GetOptimizerStateObject(context.node.input_tensor_ids.front(), OptimizerStateRole::kMomentum);
  MS_CHECK_TRUE_MSG(grad != nullptr && state != nullptr &&
                      grad->bytes == static_cast<size_t>(elements) * sizeof(float) &&
                      state->bytes == static_cast<size_t>(elements) * sizeof(float),
                    RET_ERROR, "QAS optimizer gradient or momentum is not FP32-sized.");
  return RET_OK;
}

int QasOptimizerTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto parameter_id = context.node.input_tensor_ids.front();
  const auto *parameter = context.graph.forward_tensors.at(parameter_id).tensor;
  const int elements = parameter->ElementsNum();
  const int channels = static_cast<int>(parameter->quant_params().size());
  const int inner_size = elements / channels;
  std::vector<float> inv_scale_square(channels);
  for (int channel = 0; channel < channels; ++channel) {
    const float scale = static_cast<float>(parameter->quant_params().at(channel).scale);
    MS_CHECK_TRUE_MSG(scale > 0.0f, RET_ERROR, "QAS optimizer scale must be positive.");
    inv_scale_square[channel] = 1.0f / (scale * scale);
  }
  const auto parameter_addr = context.addresses.ForwardAddr(parameter_id);
  const auto grad_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto momentum_addr = context.addresses.OptimizerStateAddr(parameter_id, OptimizerStateRole::kMomentum);
  MS_CHECK_TRUE_MSG(!parameter_addr.empty() && !grad_addr.empty() && !momentum_addr.empty(), RET_ERROR,
                    "QAS optimizer has an empty generated address.");
  Collect(coder_context, {"nnacl_c/int8_grad/sgd_int8.h"}, {"sgd_int8.c"});
  Serializer code;
  code.precision(std::numeric_limits<float>::max_digits10);
  code << TrainNodeTag(context.node);
  const auto scale_name = "qas_inv_scale_square_" + std::to_string(context.node.id);
  code.CodeArray(scale_name, inv_scale_square.data(), channels);
  code.CodeFunction(parameter->data_type() == kNumberTypeInt8 ? "SgdMomentumUpdateInt8" : "SgdMomentumUpdateInt32",
                    parameter_addr, momentum_addr, grad_addr, scale_name, channels, inner_size,
                    FloatLiteral(context.train_param.learning_rate), FloatLiteral(context.train_param.momentum));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
