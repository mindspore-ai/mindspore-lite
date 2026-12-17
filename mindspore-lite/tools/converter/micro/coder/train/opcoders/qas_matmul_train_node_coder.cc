/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/qas_matmul_train_node_coder.h"

#include <limits>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/matmul_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kMinimumInputCount = 2;
constexpr size_t kInputCountWithBias = 3;
constexpr size_t kOutputCount = 1;
constexpr size_t kDataInputIndex = 0;
constexpr size_t kWeightInputIndex = 1;
constexpr size_t kBiasInputIndex = 2;
constexpr size_t kMatrixRank = 2;
constexpr size_t kBatchDimension = 0;
constexpr size_t kFeatureDimension = 1;
constexpr size_t kPerTensorQuantParamCount = 1;
constexpr int kTransposeEnabled = 1;
constexpr int kTransposeDisabled = 0;
}  // namespace

int QasMatMulTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(Configurator::GetInstance()->target() == kRiscV, RET_NOT_SUPPORT,
                    "QAS MatMul training currently supports only the RISC-V forward coder.");
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() >= kMinimumInputCount &&
        forward->inputs.size() <= kInputCountWithBias && forward->outputs.size() == kOutputCount)) {
    MS_LOG(ERROR) << "QAS MatMul requires data, weight, optional bias and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kDataInputIndex));
  const auto *weight = ForwardTensorOf(context.graph, forward->inputs.at(kWeightInputIndex));
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(x != nullptr && weight != nullptr && y != nullptr, RET_NULL_PTR, "QAS MatMul tensor is nullptr.");
  if (!(x->tensor->data_type() == kNumberTypeInt8 && weight->tensor->data_type() == kNumberTypeInt8 &&
        y->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS MatMul currently requires INT8 input, weight and output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(x->tensor->shape().size() == kMatrixRank && weight->tensor->shape().size() == kMatrixRank &&
        y->tensor->shape().size() == kMatrixRank)) {
    MS_LOG(ERROR) << "QAS MatMul currently requires rank-2 tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *parameter =
    static_cast<const MatMulParameter *>(static_cast<const void *>(forward->op_coder->get_parameter()));
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS MatMul parameter is nullptr.");
  if (!(!parameter->a_transpose_ && parameter->b_transpose_ && parameter->act_type_ == ActType_No)) {
    MS_LOG(ERROR) << "QAS MatMul currently requires non-transposed A, "
                     "transposed B and no fused activation: "
                  << context.node.name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(
    !x->tensor->quant_params().empty() && !weight->tensor->quant_params().empty() && !y->tensor->quant_params().empty(),
    RET_ERROR, "QAS MatMul requires input, weight and output quantization parameters.");
  const int output_size = y->tensor->shape().at(kFeatureDimension);
  const auto quant_count = weight->tensor->quant_params().size();
  if (!(quant_count == kPerTensorQuantParamCount || quant_count == static_cast<size_t>(output_size))) {
    MS_LOG(ERROR) << "QAS MatMul weight quantization must be per-tensor "
                     "or per-output-channel: "
                  << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (forward->inputs.size() == kInputCountWithBias) {
    const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kBiasInputIndex));
    if (!(bias != nullptr && bias->tensor->data_type() == kNumberTypeInt32 &&
          bias->tensor->ElementsNum() == output_size)) {
      MS_LOG(ERROR) << "QAS MatMul bias must be INT32 with one value per output channel: " << context.node.name;
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}

int QasMatMulTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto x_id = forward.inputs.at(kDataInputIndex);
  const auto weight_id = forward.inputs.at(kWeightInputIndex);
  const auto *x = context.graph.forward_tensors.at(x_id).tensor;
  const auto *weight = context.graph.forward_tensors.at(weight_id).tensor;
  const auto *y = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  const int batch = x->shape().at(kBatchDimension);
  const int input_size = x->shape().at(kFeatureDimension);
  const int output_size = y->shape().at(kFeatureDimension);
  const float input_scale = static_cast<float>(x->quant_params().front().scale);
  const float output_scale = static_cast<float>(y->quant_params().front().scale);
  MS_CHECK_TRUE_MSG(input_scale > 0.0f && output_scale > 0.0f, RET_ERROR, "QAS MatMul scale must be positive.");
  std::vector<float> effective_scale(output_size);
  std::vector<int32_t> weight_zero_points(output_size);
  const auto weight_quant = weight->quant_params();
  for (int out = 0; out < output_size; ++out) {
    const auto &quant = weight_quant.at(weight_quant.size() == kPerTensorQuantParamCount ? kDataInputIndex : out);
    MS_CHECK_TRUE_MSG(quant.scale > 0.0, RET_ERROR, "QAS MatMul weight scale must be positive.");
    effective_scale[out] = input_scale * static_cast<float>(quant.scale) / output_scale;
    weight_zero_points[out] = quant.zeroPoint;
  }
  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  MS_CHECK_TRUE_MSG(dw_id != kInvalidGradTensorId, RET_ERROR, "QAS MatMul trainable weight has no dW.");
  const std::string dx_addr = dx_id == kInvalidGradTensorId ? "NULL" : context.addresses.GradAddr(dx_id);
  const auto dw_addr = context.addresses.GradAddr(dw_id);
  std::string db_addr = "NULL";
  if (forward.inputs.size() == kInputCountWithBias) {
    const auto db_id = OutputGradForTensor(context.node, forward.inputs.at(kBiasInputIndex));
    if (db_id != kInvalidGradTensorId) {
      db_addr = context.addresses.GradAddr(db_id);
    }
  }
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto x_addr = context.addresses.ForwardAddr(x_id);
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dw_addr.empty() && !x_addr.empty() && !weight_addr.empty(), RET_ERROR,
                    "QAS MatMul backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/int8_grad/matmul_grad_int8.h"}, {"matmul_grad_int8.c"});
  Serializer code;
  code.precision(std::numeric_limits<float>::max_digits10);
  code << TrainNodeTag(context.node);
  const auto scale_name = "qas_effective_scale_" + std::to_string(context.node.id);
  code.CodeArray(scale_name, effective_scale.data(), output_size);
  const auto *parameter =
    static_cast<const MatMulParameter *>(static_cast<const void *>(forward.op_coder->get_parameter()));
  const auto zero_point_name = "qas_weight_zero_point_" + std::to_string(context.node.id);
  code.CodeArray(zero_point_name, weight_zero_points.data(), output_size);
  code.CodeFunction("MatMulGradInt8Ex", x_addr, weight_addr, dy_addr, dx_addr, dw_addr, db_addr, scale_name,
                    zero_point_name, x->quant_params().front().zeroPoint, batch, input_size, output_size,
                    parameter->b_transpose_ ? kTransposeEnabled : kTransposeDisabled);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
