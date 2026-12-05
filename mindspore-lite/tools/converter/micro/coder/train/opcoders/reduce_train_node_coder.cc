/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/reduce_train_node_coder.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/reduce_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kReduceInputCount = 2;

struct ReduceGradConfig {
  std::vector<int32_t> input_shape;
  std::vector<int32_t> axes;
  float scale{1.0f};
  bool keep_dims{false};
};

int ReadAxes(const ForwardTensor &axes_tensor, int rank, const std::string &node_name, std::vector<int32_t> *axes) {
  MS_CHECK_TRUE_MSG(axes != nullptr, RET_NULL_PTR, "Reduce axes output is nullptr.");
  if (!(axes_tensor.tensor != nullptr && axes_tensor.is_const && axes_tensor.tensor->data_type() == kNumberTypeInt32)) {
    MS_LOG(ERROR) << "FP32 Reduce backward requires constant int32 axes: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const int axes_num = axes_tensor.tensor->ElementsNum();
  if (!(axes_num >= 0 && axes_num <= rank)) {
    MS_LOG(ERROR) << "FP32 Reduce backward axes count is invalid: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(axes_num == 0 || axes_tensor.tensor->data() != nullptr)) {
    MS_LOG(ERROR) << "FP32 Reduce backward axes data is nullptr: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const auto *axes_data = static_cast<const int32_t *>(axes_tensor.tensor->data());
  std::vector<bool> seen(static_cast<size_t>(rank), false);
  for (int i = 0; i < axes_num; ++i) {
    int axis = axes_data[i];
    if (axis < 0) {
      axis += rank;
    }
    if (!(axis >= 0 && axis < rank && !seen.at(static_cast<size_t>(axis)))) {
      MS_LOG(ERROR) << "FP32 Reduce backward requires valid unique axes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    seen.at(static_cast<size_t>(axis)) = true;
    axes->push_back(axis);
  }
  if (axes->empty()) {
    for (int axis = 0; axis < rank; ++axis) {
      axes->push_back(axis);
    }
  }
  return RET_OK;
}

int ValidateReduce(const TrainingGraph &graph, const ForwardNode &forward, const std::string &node_name,
                   ReduceGradConfig *config) {
  MS_CHECK_TRUE_MSG(config != nullptr, RET_NULL_PTR, "Reduce gradient config is nullptr.");
  if (!(forward.op_coder != nullptr && forward.inputs.size() == kReduceInputCount && forward.outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Reduce backward requires data, constant axes, and one output: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(graph, forward.inputs.at(0));
  const auto *axes_tensor = ForwardTensorOf(graph, forward.inputs.at(1));
  const auto *output = ForwardTensorOf(graph, forward.outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, node_name), "check Reduce input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, node_name), "check Reduce output failed.");
  if (!(axes_tensor != nullptr)) {
    MS_LOG(ERROR) << "Reduce axes tensor is nullptr: " << node_name;
    return RET_NULL_PTR;
  }

  const auto &input_shape = input->tensor->shape();
  const int rank = static_cast<int>(input_shape.size());
  if (!(rank > 0 && rank <= C8NUM)) {
    MS_LOG(ERROR) << "FP32 Reduce backward requires input rank from 1 to 8: " << node_name;
    return RET_NOT_SUPPORT;
  }
  size_t input_elements = 1;
  config->input_shape.assign(input_shape.begin(), input_shape.end());
  for (int dimension : input_shape) {
    if (!(dimension > 0 && !SIZE_MUL_OVERFLOW(input_elements, static_cast<size_t>(dimension)))) {
      MS_LOG(ERROR) << "FP32 Reduce backward requires positive non-overflowing static shape: " << node_name;
      return RET_NOT_SUPPORT;
    }
    input_elements *= static_cast<size_t>(dimension);
  }
  if (!(input_elements <= static_cast<size_t>(std::numeric_limits<int>::max()))) {
    MS_LOG(ERROR) << "FP32 Reduce backward input element count exceeds int: " << node_name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_RET_CODE(ReadAxes(*axes_tensor, rank, node_name, &config->axes), "read Reduce axes failed.");

  const auto *parameter = reinterpret_cast<const ReduceParameter *>(forward.op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "Reduce parameter is nullptr: " << node_name;
    return RET_NULL_PTR;
  }
  const bool is_sum = parameter->mode_ == static_cast<int>(schema::ReduceMode_ReduceSum);
  const bool is_mean = parameter->mode_ == static_cast<int>(schema::ReduceMode_ReduceMean);
  if (!(is_sum || is_mean)) {
    MS_LOG(ERROR) << "FP32 Reduce backward only supports ReduceSum and ReduceMean: " << node_name;
    return RET_NOT_SUPPORT;
  }
  config->keep_dims = parameter->keep_dims_;

  std::vector<bool> reduced(static_cast<size_t>(rank), false);
  size_t reduce_elements = 1;
  for (int axis : config->axes) {
    reduced.at(static_cast<size_t>(axis)) = true;
    reduce_elements *= static_cast<size_t>(input_shape.at(static_cast<size_t>(axis)));
  }
  config->scale = is_mean ? 1.0f / static_cast<float>(reduce_elements) : 1.0f;
  std::vector<int> expected_output_shape;
  for (int axis = 0; axis < rank; ++axis) {
    if (reduced.at(static_cast<size_t>(axis))) {
      if (config->keep_dims) {
        expected_output_shape.push_back(1);
      }
    } else {
      expected_output_shape.push_back(input_shape.at(static_cast<size_t>(axis)));
    }
  }
  if (!(output->tensor->shape() == expected_output_shape)) {
    MS_LOG(ERROR) << "FP32 Reduce backward output shape does not match axes and keep_dims: " << node_name;
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int ReduceTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr)) {
    MS_LOG(ERROR) << "Reduce forward node is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1 &&
        context.node.output_tensor_ids.size() == 1 &&
        context.node.output_tensor_ids.front() == forward->inputs.front())) {
    MS_LOG(ERROR) << "FP32 Reduce backward requires one position-matched dy and dx: " << context.node.name;
    return RET_ERROR;
  }
  ReduceGradConfig config;
  MS_CHECK_RET_CODE(ValidateReduce(context.graph, *forward, context.node.name, &config),
                    "validate Reduce backward failed.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  if (!(input != nullptr && input->tensor != nullptr && output != nullptr && output->tensor != nullptr)) {
    MS_LOG(ERROR) << "FP32 Reduce forward tensor is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.front());
  if (!(dx_id != kInvalidGradTensorId)) {
    MS_LOG(ERROR) << "FP32 Reduce backward cannot resolve dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *dx = context.memory_plan.GetGradObject(dx_id);
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 Reduce gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  return RET_OK;
}

int ReduceTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  ReduceGradConfig config;
  const auto &forward = *context.node.forward_node;
  MS_CHECK_RET_CODE(ValidateReduce(context.graph, forward, context.node.name, &config),
                    "validate Reduce backward failed.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.front());
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "Reduce backward cannot resolve dx.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty() && dy_addr != dx_addr, RET_NOT_SUPPORT,
                    "Reduce backward requires distinct non-empty dy and dx addresses.");

  Collect(coder_context, {"nnacl_c/fp32_grad/reduce_grad_fp32.h"}, {"reduce_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("reduce_grad_input_shape", config.input_shape.data(), config.input_shape.size());
  code.CodeArray("reduce_grad_axes", config.axes.data(), config.axes.size());
  code.CodeFunction("ReduceGradFp32", dy_addr, dx_addr, "reduce_grad_input_shape", "reduce_grad_axes",
                    config.input_shape.size(), config.axes.size(), config.scale);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
