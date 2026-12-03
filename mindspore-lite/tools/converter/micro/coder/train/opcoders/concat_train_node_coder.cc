/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/concat_train_node_coder.h"

#include <cstddef>
#include <string>

#include "include/errorcode.h"
#include "nnacl_c/concat_parameter.h"
#include "nnacl_c/op_base.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kBinaryInputCount = 2;
constexpr size_t kBinaryOutputCount = 2;

struct ConcatGradInfo {
  int axis{0};
  size_t outer_size{1};
  size_t axis_size0{0};
  size_t axis_size1{0};
  size_t inner_size{1};
};

int MultiplyDimension(size_t value, int dimension, size_t *result, const std::string &node_name) {
  MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "Concat dimension result is nullptr.");
  if (!(dimension > 0 && !SIZE_MUL_OVERFLOW(value, static_cast<size_t>(dimension)))) {
    MS_LOG(ERROR) << "FP32 Concat backward requires positive static shapes without overflow: " << node_name;
    return RET_NOT_SUPPORT;
  }
  *result = value * static_cast<size_t>(dimension);
  return RET_OK;
}

int BuildConcatGradInfo(const Tensor &input0, const Tensor &input1, const Tensor &output,
                        const ConcatParameter &parameter, const std::string &node_name, ConcatGradInfo *info) {
  MS_CHECK_TRUE_MSG(info != nullptr, RET_NULL_PTR, "Concat gradient info is nullptr.");
  const auto &shape0 = input0.shape();
  const auto &shape1 = input1.shape();
  const auto &output_shape = output.shape();
  if (!(!shape0.empty() && shape0.size() == shape1.size() && shape0.size() == output_shape.size())) {
    MS_LOG(ERROR) << "FP32 Concat backward requires equal non-zero input/output ranks: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const int rank = static_cast<int>(shape0.size());
  int axis = parameter.axis_;
  if (axis < 0) {
    axis += rank;
  }
  if (!(axis >= 0 && axis < rank)) {
    MS_LOG(ERROR) << "FP32 Concat backward axis is out of range: " << node_name << ", axis=" << parameter.axis_
                  << ", rank=" << rank;
    return RET_NOT_SUPPORT;
  }

  info->axis = axis;
  info->outer_size = 1;
  info->inner_size = 1;
  for (int dimension = 0; dimension < rank; ++dimension) {
    if (!(shape0.at(dimension) > 0 && shape1.at(dimension) > 0 && output_shape.at(dimension) > 0)) {
      MS_LOG(ERROR) << "FP32 Concat backward requires positive static shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    if (dimension == axis) {
      const int64_t expected = static_cast<int64_t>(shape0.at(dimension)) + shape1.at(dimension);
      if (!(expected == output_shape.at(dimension))) {
        MS_LOG(ERROR) << "FP32 Concat backward output axis size does not match inputs: " << node_name;
        return RET_ERROR;
      }
      info->axis_size0 = static_cast<size_t>(shape0.at(dimension));
      info->axis_size1 = static_cast<size_t>(shape1.at(dimension));
      continue;
    }
    if (!(shape0.at(dimension) == shape1.at(dimension) && shape0.at(dimension) == output_shape.at(dimension))) {
      MS_LOG(ERROR) << "FP32 Concat backward non-axis dimensions do not match: " << node_name
                    << ", dimension=" << dimension;
      return RET_ERROR;
    }
    if (dimension < axis) {
      MS_CHECK_RET_CODE(MultiplyDimension(info->outer_size, shape0.at(dimension), &info->outer_size, node_name),
                        "calculate Concat outer size failed.");
    } else {
      MS_CHECK_RET_CODE(MultiplyDimension(info->inner_size, shape0.at(dimension), &info->inner_size, node_name),
                        "calculate Concat inner size failed.");
    }
  }
  if (!(!SIZE_MUL_OVERFLOW(info->axis_size0, info->inner_size) &&
        !SIZE_MUL_OVERFLOW(info->axis_size1, info->inner_size))) {
    MS_LOG(ERROR) << "FP32 Concat backward axis block size overflows: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const size_t block0 = info->axis_size0 * info->inner_size;
  const size_t block1 = info->axis_size1 * info->inner_size;
  if (!(block0 <= SIZE_MAX - block1)) {
    MS_LOG(ERROR) << "FP32 Concat backward output block size overflows: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const size_t output_block = block0 + block1;
  if (!(!SIZE_MUL_OVERFLOW(info->outer_size, output_block))) {
    MS_LOG(ERROR) << "FP32 Concat backward element count overflows: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const size_t element_count = info->outer_size * output_block;
  if (!(!SIZE_MUL_OVERFLOW(element_count, sizeof(float)))) {
    MS_LOG(ERROR) << "FP32 Concat backward byte size overflows: " << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int ConcatTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && forward->inputs.size() == kBinaryInputCount &&
        forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Concat backward requires exactly two inputs and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == kBinaryOutputCount &&
        context.node.output_tensor_ids.size() == kBinaryOutputCount)) {
    MS_LOG(ERROR) << "FP32 Concat backward requires one dy and two position-matched dx gradients: "
                  << context.node.name;
    return RET_ERROR;
  }
  if (!(context.node.output_tensor_ids.at(0) == forward->inputs.at(0) &&
        context.node.output_tensor_ids.at(1) == forward->inputs.at(1))) {
    MS_LOG(ERROR) << "FP32 Concat backward gradient outputs do not match input positions: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input0 = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *input1 = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input0, context.node.name), "check Concat input0 failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(input1, context.node.name), "check Concat input1 failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Concat output failed.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx0 = context.memory_plan.GetGradObject(context.node.output_grad_ids.at(0));
  const auto *dx1 = context.memory_plan.GetGradObject(context.node.output_grad_ids.at(1));
  if (!(dy != nullptr && dx0 != nullptr && dx1 != nullptr && dy->bytes == output->tensor->Size() &&
        dx0->bytes == input0->tensor->Size() && dx1->bytes == input1->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 Concat gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  const auto *parameter = reinterpret_cast<const ConcatParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "Concat parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  ConcatGradInfo info;
  return BuildConcatGradInfo(*input0->tensor, *input1->tensor, *output->tensor, *parameter, context.node.name, &info);
}

int ConcatTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input0 = context.graph.forward_tensors.at(forward.inputs.at(0)).tensor;
  const auto *input1 = context.graph.forward_tensors.at(forward.inputs.at(1)).tensor;
  const auto *output = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  const auto *parameter = reinterpret_cast<const ConcatParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(input0 != nullptr && input1 != nullptr && output != nullptr && parameter != nullptr, RET_NULL_PTR,
                    "Concat codegen input is nullptr.");
  ConcatGradInfo info;
  MS_CHECK_RET_CODE(BuildConcatGradInfo(*input0, *input1, *output, *parameter, context.node.name, &info),
                    "build Concat gradient info failed.");

  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx0_addr = context.addresses.GradAddr(context.node.output_grad_ids.at(0));
  const auto dx1_addr = context.addresses.GradAddr(context.node.output_grad_ids.at(1));
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx0_addr.empty() && !dx1_addr.empty(), RET_ERROR,
                    "Concat backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/fp32_grad/concat_grad_fp32.h"}, {"concat_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("ConcatGradFp32", dy_addr, dx0_addr, dx1_addr, info.outer_size, info.axis_size0, info.axis_size1,
                    info.inner_size);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
