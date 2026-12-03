/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/transpose_train_node_coder.h"

#include <cstdint>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/transpose_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kTransposeInputCount = 2;

int ValidateTranspose(const ForwardTensor &input, const ForwardTensor &perm_tensor, const ForwardTensor &output,
                      const std::string &node_name, std::vector<int32_t> *perm) {
  if (!(input.tensor != nullptr && perm_tensor.tensor != nullptr && output.tensor != nullptr)) {
    MS_LOG(ERROR) << "FP32 Transpose backward forward tensor is nullptr: " << node_name;
    return RET_NULL_PTR;
  }
  const auto &input_shape = input.tensor->shape();
  const auto &output_shape = output.tensor->shape();
  const int rank = static_cast<int>(input_shape.size());
  if (!(rank > 0 && rank < MAX_TRANSPOSE_DIM_SIZE && output_shape.size() == input_shape.size())) {
    MS_LOG(ERROR) << "FP32 Transpose backward requires equal static "
                     "input/output ranks from 1 to 19: "
                  << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(perm_tensor.is_const && perm_tensor.tensor->data_type() == kNumberTypeInt32 &&
        perm_tensor.tensor->data() != nullptr && perm_tensor.tensor->ElementsNum() == rank)) {
    MS_LOG(ERROR) << "FP32 Transpose backward requires a constant int32 full-rank perm: " << node_name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(perm != nullptr, RET_NULL_PTR, "FP32 Transpose backward perm output is nullptr.");
  const auto *perm_data = static_cast<const int32_t *>(perm_tensor.tensor->data());
  perm->assign(perm_data, perm_data + rank);
  std::vector<bool> visited(static_cast<size_t>(rank), false);
  size_t element_count = 1;
  for (int axis = 0; axis < rank; ++axis) {
    const int perm_axis = perm->at(axis);
    if (!(input_shape.at(axis) > 0 && output_shape.at(axis) > 0)) {
      MS_LOG(ERROR) << "FP32 Transpose backward requires positive static shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    if (!(perm_axis >= 0 && perm_axis < rank && !visited.at(perm_axis))) {
      MS_LOG(ERROR) << "FP32 Transpose backward perm is not a valid permutation: " << node_name << ", axis=" << axis
                    << ", value=" << perm_axis;
      return RET_ERROR;
    }
    visited.at(perm_axis) = true;
    if (!(output_shape.at(axis) == input_shape.at(perm_axis))) {
      MS_LOG(ERROR) << "FP32 Transpose backward output shape does not match perm: " << node_name << ", axis=" << axis;
      return RET_ERROR;
    }
    if (!(!SIZE_MUL_OVERFLOW(element_count, static_cast<size_t>(input_shape.at(axis))))) {
      MS_LOG(ERROR) << "FP32 Transpose backward element count overflows: " << node_name;
      return RET_NOT_SUPPORT;
    }
    element_count *= static_cast<size_t>(input_shape.at(axis));
  }
  if (!(!SIZE_MUL_OVERFLOW(element_count, sizeof(float)))) {
    MS_LOG(ERROR) << "FP32 Transpose backward byte size overflows: " << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int TransposeTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() == kTransposeInputCount && forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Transpose backward requires data, constant perm, and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1 &&
        context.node.output_tensor_ids.size() == 1 &&
        context.node.output_tensor_ids.front() == forward->inputs.front())) {
    MS_LOG(ERROR) << "FP32 Transpose backward requires one position-matched dy and dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *perm_tensor = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check Transpose input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Transpose output failed.");
  if (!(perm_tensor != nullptr)) {
    MS_LOG(ERROR) << "Transpose perm tensor is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size() &&
        dy->bytes == dx->bytes)) {
    MS_LOG(ERROR) << "FP32 Transpose gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  std::vector<int32_t> perm;
  return ValidateTranspose(*input, *perm_tensor, *output, context.node.name, &perm);
}

int TransposeTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input = ForwardTensorOf(context.graph, forward.inputs.at(0));
  const auto *perm_tensor = ForwardTensorOf(context.graph, forward.inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && perm_tensor != nullptr && output != nullptr, RET_NULL_PTR,
                    "Transpose codegen input is nullptr.");
  std::vector<int32_t> perm;
  MS_CHECK_RET_CODE(ValidateTranspose(*input, *perm_tensor, *output, context.node.name, &perm),
                    "validate Transpose backward failed.");

  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "Transpose backward has an empty generated address.");
  const auto &shape = input->tensor->shape();
  const int rank = static_cast<int>(shape.size());
  std::vector<int32_t> input_shape(shape.begin(), shape.end());
  Collect(coder_context, {"nnacl_c/fp32_grad/transpose_grad_fp32.h"}, {"transpose_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("transpose_grad_input_shape", input_shape.data(), rank);
  code.CodeArray("transpose_grad_perm", perm.data(), rank);
  code.CodeFunction("TransposeGradFp32", dy_addr, dx_addr, "transpose_grad_input_shape", "transpose_grad_perm", rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
