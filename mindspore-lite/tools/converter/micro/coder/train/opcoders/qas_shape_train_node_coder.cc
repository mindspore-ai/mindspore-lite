/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_shape_train_node_coder.h"

#include <cstdint>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/transpose_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kSingleTensorCount = 1;
constexpr size_t kTransposeInputCount = 2;
constexpr size_t kPermutationInputIndex = 1;

bool IsQasDataTensor(const ForwardTensor *tensor) {
  return tensor != nullptr && tensor->tensor != nullptr &&
         (tensor->tensor->data_type() == kNumberTypeInt8 || tensor->tensor->data_type() == kNumberTypeInt32);
}

int ReadPermutation(const ForwardTensor *tensor, int rank, std::vector<int32_t> *perm) {
  MS_CHECK_TRUE_MSG(tensor != nullptr && tensor->tensor != nullptr && perm != nullptr, RET_NULL_PTR,
                    "QAS Transpose permutation is nullptr.");
  MS_CHECK_TRUE_MSG(tensor->is_const && tensor->tensor->data_type() == kNumberTypeInt32 &&
                      tensor->tensor->data() != nullptr && tensor->tensor->ElementsNum() == rank,
                    RET_NOT_SUPPORT, "QAS Transpose requires a constant full-rank INT32 permutation.");
  const auto *data = static_cast<const int32_t *>(tensor->tensor->data());
  perm->assign(data, data + rank);
  std::vector<bool> seen(rank, false);
  for (int axis : *perm) {
    MS_CHECK_TRUE_MSG(axis >= 0 && axis < rank && !seen.at(axis), RET_ERROR, "QAS Transpose permutation is invalid.");
    seen.at(axis) = true;
  }
  return RET_OK;
}
}  // namespace

int QasShapeTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && !forward->inputs.empty() && forward->outputs.size() == kSingleTensorCount &&
                      context.node.input_grad_ids.size() == kSingleTensorCount &&
                      context.node.output_grad_ids.size() == kSingleTensorCount,
                    RET_ERROR, "QAS shape-only backward requires one data input, output, dy and dx.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  if (!(IsQasDataTensor(input) && IsQasDataTensor(output) &&
        input->tensor->ElementsNum() == output->tensor->ElementsNum())) {
    MS_LOG(ERROR) << "QAS shape-only op requires equal-size quantized tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int QasShapeTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  const auto *grad = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty() && grad != nullptr, RET_ERROR,
                    "QAS shape-only backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/fp32_grad/reshape_grad_fp32.h"}, {"reshape_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("ReshapeGradFp32", dy_addr, dx_addr, grad->bytes);
  coder_context->AppendCode(code.str());
  return RET_OK;
}

int QasTransposeTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->inputs.size() == kTransposeInputCount &&
                      forward->outputs.size() == kSingleTensorCount &&
                      context.node.input_grad_ids.size() == kSingleTensorCount &&
                      context.node.output_grad_ids.size() == kSingleTensorCount,
                    RET_ERROR, "QAS Transpose backward requires data, permutation, output, dy and dx.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(
    IsQasDataTensor(input) && IsQasDataTensor(output) && input->tensor->data_type() == output->tensor->data_type(),
    RET_NOT_SUPPORT, "QAS Transpose requires matching quantized types.");
  const auto input_shape = input->tensor->shape();
  const auto output_shape = output->tensor->shape();
  MS_CHECK_TRUE_MSG(
    !input_shape.empty() && input_shape.size() <= MAX_SHAPE_SIZE && input_shape.size() == output_shape.size(),
    RET_NOT_SUPPORT, "QAS Transpose requires equal, supported input and output ranks.");
  std::vector<int32_t> perm;
  MS_CHECK_RET_CODE(ReadPermutation(ForwardTensorOf(context.graph, forward->inputs.at(kPermutationInputIndex)),
                                    static_cast<int>(input_shape.size()), &perm),
                    "read QAS Transpose permutation failed.");
  size_t bytes = sizeof(float);
  for (size_t axis = 0; axis < perm.size(); ++axis) {
    const int dim = output_shape[axis];
    MS_CHECK_TRUE_MSG(dim > 0 && dim == input_shape[perm[axis]], RET_ERROR,
                      "QAS Transpose output shape does not match permutation.");
    MS_CHECK_TRUE_MSG(!SIZE_MUL_OVERFLOW(bytes, static_cast<size_t>(dim)), RET_NOT_SUPPORT,
                      "QAS Transpose gradient size overflows.");
    bytes *= static_cast<size_t>(dim);
  }
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == bytes && dx->bytes == bytes, RET_NOT_SUPPORT,
                    "QAS Transpose requires size-matched FP32 gradients.");
  return RET_OK;
}

int QasTransposeTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input = ForwardTensorOf(context.graph, forward.inputs.front());
  if (!(input != nullptr && input->tensor != nullptr)) {
    MS_LOG(ERROR) << "QAS Transpose input tensor is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  std::vector<int32_t> perm;
  const int rank = static_cast<int>(input->tensor->shape().size());
  MS_CHECK_RET_CODE(
    ReadPermutation(ForwardTensorOf(context.graph, forward.inputs.at(kPermutationInputIndex)), rank, &perm),
    "read QAS Transpose permutation failed.");
  const auto input_shape = input->tensor->shape();
  std::vector<int32_t> shape(input_shape.begin(), input_shape.end());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "QAS Transpose backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/fp32_grad/transpose_grad_fp32.h"}, {"transpose_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto shape_name = "qas_transpose_shape_" + suffix;
  const auto perm_name = "qas_transpose_perm_" + suffix;
  code.CodeArray(shape_name, shape.data(), rank);
  code.CodeArray(perm_name, perm.data(), rank);
  code.CodeFunction("TransposeGradFp32", dy_addr, dx_addr, shape_name, perm_name, rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
