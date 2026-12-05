/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/matmul_train_node_coder.h"
#include <string>
#include "include/errorcode.h"
#include "nnacl_c/matmul_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kDataInputIndex = 0;
constexpr size_t kWeightInputIndex = 1;
constexpr size_t kBiasInputIndex = 2;
constexpr size_t kBatchDimensionIndex = 0;
constexpr size_t kFeatureDimensionIndex = 1;
constexpr size_t kMatMulRank = 2;
constexpr size_t kMinimumInputCount = 2;
constexpr size_t kMaximumInputCount = 3;
constexpr size_t kOutputCount = 1;
constexpr int kGeneratedFalse = 0;
constexpr int kGeneratedTrue = 1;
}  // namespace

int MatMulTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() >= kMinimumInputCount &&
        forward->inputs.size() <= kMaximumInputCount && forward->outputs.size() == kOutputCount)) {
    MS_LOG(ERROR) << "FP32 MatMul backward requires two or three inputs and one output: " << context.node.name;
    return RET_ERROR;
  }
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kDataInputIndex));
  const auto *weight = ForwardTensorOf(context.graph, forward->inputs.at(kWeightInputIndex));
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(x, context.node.name), "check MatMul input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(weight, context.node.name), "check MatMul weight failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(y, context.node.name), "check MatMul output failed.");
  if (!(x->tensor->shape().size() == kMatMulRank && weight->tensor->shape().size() == kMatMulRank &&
        y->tensor->shape().size() == kMatMulRank)) {
    MS_LOG(ERROR) << "FP32 MatMul backward currently requires rank-2 tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(context.node.input_grad_ids.size() == kOutputCount, RET_ERROR,
                    "MatMul backward requires exactly one output gradient.");
  auto *parameter = reinterpret_cast<MatMulParameter *>(forward->op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "MatMul parameter is nullptr.");
  if (!(!parameter->a_transpose_)) {
    MS_LOG(ERROR) << "FP32 MatMul backward does not support transposed input A: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter->act_type_ == ActType_No || parameter->act_type_ == ActType_Relu)) {
    MS_LOG(ERROR) << "FP32 MatMul backward only supports no activation or ReLU: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const int batch = x->tensor->shape().at(kBatchDimensionIndex);
  const int input_size = x->tensor->shape().at(kFeatureDimensionIndex);
  const int output_size = y->tensor->shape().at(kFeatureDimensionIndex);
  if (!(batch > 0 && input_size > 0 && output_size > 0 && y->tensor->shape().at(kBatchDimensionIndex) == batch)) {
    MS_LOG(ERROR) << "FP32 MatMul backward input/output dimensions do not match: " << context.node.name;
    return RET_ERROR;
  }
  const auto &weight_shape = weight->tensor->shape();
  if (!(parameter->b_transpose_ ? weight_shape.at(kBatchDimensionIndex) == output_size &&
                                    weight_shape.at(kFeatureDimensionIndex) == input_size
                                : weight_shape.at(kBatchDimensionIndex) == input_size &&
                                    weight_shape.at(kFeatureDimensionIndex) == output_size)) {
    MS_LOG(ERROR) << "FP32 MatMul backward weight shape does not match input/output dimensions: " << context.node.name;
    return RET_ERROR;
  }
  if (forward->inputs.size() == kMaximumInputCount) {
    const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kBiasInputIndex));
    MS_CHECK_RET_CODE(CheckFp32Tensor(bias, context.node.name), "check MatMul bias failed.");
    if (!(bias->tensor->ElementsNum() == output_size)) {
      MS_LOG(ERROR) << "FP32 MatMul backward bias size does not match output size: " << context.node.name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int MatMulTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto x_id = forward.inputs.at(kDataInputIndex);
  const auto weight_id = forward.inputs.at(kWeightInputIndex);
  const auto y_id = forward.outputs.front();
  const auto *x = context.graph.forward_tensors.at(x_id).tensor;
  const auto *y = context.graph.forward_tensors.at(y_id).tensor;
  auto *parameter = reinterpret_cast<MatMulParameter *>(forward.op_coder->get_parameter());
  const int batch = x->shape().at(kBatchDimensionIndex);
  const int input_size = x->shape().at(kFeatureDimensionIndex);
  const int output_size = y->shape().at(kFeatureDimensionIndex);
  const bool weight_transposed = parameter->b_transpose_;
  const auto x_addr = context.addresses.ForwardAddr(x_id);
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  std::string y_addr = "NULL";
  if (parameter->act_type_ == ActType_Relu) {
    y_addr = context.addresses.ForwardAddr(y_id);
  }
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  MS_CHECK_TRUE_MSG(!x_addr.empty() && !weight_addr.empty() &&
                      (parameter->act_type_ != ActType_Relu || !y_addr.empty()) && !dy_addr.empty(),
                    RET_ERROR, "MatMul backward has an empty generated address.");
  const auto dx_id = OutputGradForTensor(context.node, x_id);
  std::string dx_addr = "NULL";
  if (dx_id != kInvalidGradTensorId) {
    dx_addr = context.addresses.GradAddr(dx_id);
    MS_CHECK_TRUE_MSG(!dx_addr.empty(), RET_ERROR, "MatMul dX address is empty.");
  }
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  MS_CHECK_TRUE_MSG(dw_id != kInvalidGradTensorId, RET_ERROR, "MatMul trainable weight has no dW output.");
  const auto dw_addr = context.addresses.GradAddr(dw_id);
  MS_CHECK_TRUE_MSG(!dw_addr.empty(), RET_ERROR, "MatMul dW address is empty.");
  std::string db_addr = "NULL";
  if (forward.inputs.size() > kBiasInputIndex) {
    const auto db_id = OutputGradForTensor(context.node, forward.inputs.at(kBiasInputIndex));
    if (db_id != kInvalidGradTensorId) {
      db_addr = context.addresses.GradAddr(db_id);
      MS_CHECK_TRUE_MSG(!db_addr.empty(), RET_ERROR, "MatMul dB address is empty.");
    }
  }
  Collect(coder_context, {"nnacl_c/fp32_grad/matmul_grad_fp32.h"}, {"matmul_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("MatMulGradFp32", x_addr, weight_addr, y_addr, dy_addr, dx_addr, dw_addr, db_addr, batch,
                    input_size, output_size, weight_transposed ? kGeneratedTrue : kGeneratedFalse,
                    parameter->act_type_ == ActType_Relu ? kGeneratedTrue : kGeneratedFalse);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
