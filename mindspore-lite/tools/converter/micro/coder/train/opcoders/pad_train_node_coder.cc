/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/pad_train_node_coder.h"

#include <cstdint>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/pad_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr int kPaddingValuesPerDimension = 2;
constexpr int kPaddingBeforeOffset = 0;
constexpr int kPaddingAfterOffset = 1;
constexpr size_t kSingleTensorCount = 1;

int OriginalRankPaddingOffset(int rank) { return (DEFAULT_PAD_NDIMS - rank) * kPaddingValuesPerDimension; }

int ValidatePadParameter(const PadParameter &parameter, const Tensor &input, const Tensor &output,
                         const std::string &node_name) {
  const auto &input_shape = input.shape();
  const auto &output_shape = output.shape();
  const int rank = static_cast<int>(input_shape.size());
  if (rank <= 0 || rank > DEFAULT_PAD_NDIMS || output_shape.size() != input_shape.size()) {
    MS_LOG(ERROR) << "FP32 Pad backward requires equal input/output ranks from 1 to 6: node=" << node_name
                  << ", input_rank=" << rank << ", output_rank=" << output_shape.size();
    return RET_NOT_SUPPORT;
  }
  if (parameter.pad_mode_ != static_cast<int>(schema::PaddingMode_CONSTANT)) {
    MS_LOG(ERROR) << "FP32 Pad backward currently supports CONSTANT mode only: node=" << node_name
                  << ", mode=" << parameter.pad_mode_;
    return RET_NOT_SUPPORT;
  }
  if (parameter.padding_length != MAX_PAD_SIZE) {
    MS_LOG(ERROR) << "FP32 Pad backward requires normalized paddings: node=" << node_name
                  << ", length=" << parameter.padding_length;
    return RET_NOT_SUPPORT;
  }
  const int padding_offset = OriginalRankPaddingOffset(rank);
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    const int before = parameter.paddings_[padding_offset + kPaddingValuesPerDimension * axis + kPaddingBeforeOffset];
    const int after = parameter.paddings_[padding_offset + kPaddingValuesPerDimension * axis + kPaddingAfterOffset];
    if (input_shape.at(axis) <= 0 || output_shape.at(axis) <= 0 || before < 0 || after < 0) {
      MS_LOG(ERROR) << "FP32 Pad backward requires positive static shapes and non-negative paddings: node=" << node_name
                    << ", axis=" << axis << ", input=" << input_shape.at(axis) << ", output=" << output_shape.at(axis)
                    << ", before=" << before << ", after=" << after;
      return RET_NOT_SUPPORT;
    }
    const int64_t expected_output = static_cast<int64_t>(input_shape.at(axis)) + before + after;
    if (expected_output != output_shape.at(axis)) {
      MS_LOG(ERROR) << "FP32 Pad backward output shape does not match paddings: node=" << node_name << ", axis=" << axis
                    << ", input=" << input_shape.at(axis) << ", before=" << before << ", after=" << after
                    << ", output=" << output_shape.at(axis);
      return RET_ERROR;
    }
    if (SIZE_MUL_OVERFLOW(input_elements, static_cast<size_t>(input_shape.at(axis))) ||
        SIZE_MUL_OVERFLOW(output_elements, static_cast<size_t>(output_shape.at(axis)))) {
      MS_LOG(ERROR) << "FP32 Pad backward tensor element count overflows size_t: node=" << node_name;
      return RET_NOT_SUPPORT;
    }
    input_elements *= static_cast<size_t>(input_shape.at(axis));
    output_elements *= static_cast<size_t>(output_shape.at(axis));
  }
  if (SIZE_MUL_OVERFLOW(input_elements, sizeof(float)) || SIZE_MUL_OVERFLOW(output_elements, sizeof(float))) {
    MS_LOG(ERROR) << "FP32 Pad backward tensor byte size overflows size_t: node=" << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int PadTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && !forward->inputs.empty() &&
        forward->outputs.size() == kSingleTensorCount)) {
    MS_LOG(ERROR) << "FP32 Pad backward requires one forward output: " << context.node.name;
    return RET_ERROR;
  }
  if (!(context.node.input_grad_ids.size() == kSingleTensorCount &&
        context.node.output_grad_ids.size() == kSingleTensorCount)) {
    MS_LOG(ERROR) << "FP32 Pad backward requires one dy and one dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check Pad input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Pad output failed.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 Pad gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  const auto *parameter = reinterpret_cast<const PadParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "Pad parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  return ValidatePadParameter(*parameter, *input->tensor, *output->tensor, context.node.name);
}

int PadTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.front();
  const auto output_id = forward.outputs.front();
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  const auto *output = context.graph.forward_tensors.at(output_id).tensor;
  const auto *parameter = reinterpret_cast<const PadParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr && parameter != nullptr, RET_NULL_PTR,
                    "Pad codegen input is nullptr.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "Pad backward has no dX output.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR, "Pad backward has an empty generated address.");

  const auto input_tensor_shape = input->shape();
  const auto output_tensor_shape = output->shape();
  const int rank = static_cast<int>(input_tensor_shape.size());
  std::vector<int32_t> input_shape(input_tensor_shape.begin(), input_tensor_shape.end());
  std::vector<int32_t> output_shape(output_tensor_shape.begin(), output_tensor_shape.end());
  const int padding_offset = OriginalRankPaddingOffset(rank);
  std::vector<int32_t> paddings(parameter->paddings_ + padding_offset,
                                parameter->paddings_ + padding_offset + kPaddingValuesPerDimension * rank);
  Collect(coder_context, {"nnacl_c/fp32_grad/pad_grad_fp32.h"}, {"pad_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("pad_input_shape", input_shape.data(), rank);
  code.CodeArray("pad_output_shape", output_shape.data(), rank);
  code.CodeArray("pad_paddings", paddings.data(), kPaddingValuesPerDimension * rank);
  code.CodeFunction("PadGradFp32", dy_addr, dx_addr, "pad_input_shape", "pad_output_shape", "pad_paddings", rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
