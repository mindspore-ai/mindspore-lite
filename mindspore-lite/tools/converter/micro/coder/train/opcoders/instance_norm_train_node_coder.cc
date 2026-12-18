/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/instance_norm_train_node_coder.h"

#include <string>

#include "include/errorcode.h"
#include "nnacl_c/instance_norm_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kInstanceNormInputIndex = 0;
constexpr size_t kGammaIndex = 1;
constexpr size_t kBetaIndex = 2;
constexpr size_t kInputCount = 3;

int ResolveInstanceNormShape(const Tensor *tensor, int *batch, int *channel, int *inner_size, int *nhwc) {
  MS_CHECK_TRUE_MSG(
    tensor != nullptr && batch != nullptr && channel != nullptr && inner_size != nullptr && nhwc != nullptr,
    RET_NULL_PTR, "InstanceNorm shape argument is nullptr.");
  const auto &shape = tensor->shape();
  MS_CHECK_TRUE_MSG(shape.size() == DIMENSION_3D || shape.size() == DIMENSION_4D, RET_NOT_SUPPORT,
                    "InstanceNorm training supports static rank-3/rank-4 tensors.");
  for (int dimension : shape) {
    MS_CHECK_TRUE_MSG(dimension > 0, RET_NOT_SUPPORT, "InstanceNorm training requires positive static dimensions.");
  }
  *batch = shape.front();
  *nhwc = tensor->format() == NHWC ? 1 : 0;
  if (*nhwc != 0) {
    *channel = shape.back();
    *inner_size = 1;
    for (size_t axis = 1; axis + 1 < shape.size(); ++axis) {
      MS_CHECK_TRUE_MSG(!INT_MUL_OVERFLOW(*inner_size, shape.at(axis)), RET_NOT_SUPPORT,
                        "InstanceNorm inner size overflows int.");
      *inner_size *= shape.at(axis);
    }
  } else {
    MS_CHECK_TRUE_MSG(tensor->format() == NCHW, RET_NOT_SUPPORT,
                      "InstanceNorm training supports only NCHW or NHWC layouts.");
    *channel = shape.at(1);
    *inner_size = 1;
    for (size_t axis = 2; axis < shape.size(); ++axis) {
      MS_CHECK_TRUE_MSG(!INT_MUL_OVERFLOW(*inner_size, shape.at(axis)), RET_NOT_SUPPORT,
                        "InstanceNorm inner size overflows int.");
      *inner_size *= shape.at(axis);
    }
  }
  return RET_OK;
}

int CheckGradient(const TrainNodeCodegenContext &context, GradTensorId id, const Tensor *tensor,
                  const std::string &name) {
  MS_CHECK_TRUE_MSG(id != kInvalidGradTensorId, RET_ERROR, name + " gradient is missing.");
  const auto *object = context.memory_plan.GetGradObject(id);
  MS_CHECK_TRUE_MSG(object != nullptr && tensor != nullptr &&
                      object->bytes == static_cast<size_t>(tensor->ElementsNum()) * sizeof(float),
                    RET_NOT_SUPPORT, name + " gradient buffer is not FP32-sized.");
  return RET_OK;
}

int CheckNormTypes(const TrainNodeCodegenContext &context, bool qas) {
  const auto *forward = context.node.forward_node;
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kInstanceNormInputIndex));
  const auto *gamma = ForwardTensorOf(context.graph, forward->inputs.at(kGammaIndex));
  const auto *beta = ForwardTensorOf(context.graph, forward->inputs.at(kBetaIndex));
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.front());
  if (qas) {
    for (const auto *item : {x, gamma, beta, y}) {
      MS_CHECK_TRUE_MSG(item != nullptr && item->tensor != nullptr, RET_NULL_PTR, "Missing QAS InstanceNorm tensor.");
      const auto *tensor = item->tensor;
      MS_CHECK_TRUE_MSG(tensor->data_type() == kNumberTypeInt8, RET_NOT_SUPPORT,
                        "QAS InstanceNorm requires INT8 x/gamma/beta/y.");
      MS_CHECK_TRUE_MSG(tensor->quant_params().size() == 1 && tensor->quant_params().front().scale > 0.0,
                        RET_NOT_SUPPORT, "QAS InstanceNorm requires positive per-tensor quantization parameters.");
    }
  } else {
    MS_CHECK_RET_CODE(CheckFp32Tensor(x, context.node.name), "check InstanceNorm x failed.");
    MS_CHECK_RET_CODE(CheckFp32Tensor(gamma, context.node.name), "check InstanceNorm gamma failed.");
    MS_CHECK_RET_CODE(CheckFp32Tensor(beta, context.node.name), "check InstanceNorm beta failed.");
    MS_CHECK_RET_CODE(CheckFp32Tensor(y, context.node.name), "check InstanceNorm y failed.");
  }
  return RET_OK;
}

int CheckCommon(const TrainNodeCodegenContext &context, bool qas) {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->op_coder != nullptr && forward->inputs.size() == kInputCount &&
                      forward->outputs.size() == 1 && context.node.input_grad_ids.size() == 1,
                    RET_NOT_SUPPORT, "InstanceNorm backward requires x, gamma, beta, one output and one dy.");
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kInstanceNormInputIndex));
  const auto *gamma = ForwardTensorOf(context.graph, forward->inputs.at(kGammaIndex));
  const auto *beta = ForwardTensorOf(context.graph, forward->inputs.at(kBetaIndex));
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.front());
  for (const auto *item : {x, gamma, beta, y}) {
    MS_CHECK_TRUE_MSG(item != nullptr && item->tensor != nullptr, RET_NULL_PTR,
                      "InstanceNorm forward tensor is nullptr.");
  }
  int batch = 0;
  int channel = 0;
  int inner_size = 0;
  int nhwc = 0;
  MS_CHECK_RET_CODE(ResolveInstanceNormShape(x->tensor, &batch, &channel, &inner_size, &nhwc),
                    "resolve InstanceNorm shape failed.");
  MS_CHECK_TRUE_MSG(y->tensor->shape() == x->tensor->shape() && gamma->tensor->ElementsNum() == channel &&
                      beta->tensor->ElementsNum() == channel,
                    RET_NOT_SUPPORT, "InstanceNorm output/gamma/beta shape is incompatible.");
  const auto *parameter = reinterpret_cast<const InstanceNormParameter *>(forward->op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr && parameter->epsilon_ > 0.0f, RET_NOT_SUPPORT,
                    "InstanceNorm epsilon is invalid.");
  MS_CHECK_RET_CODE(CheckNormTypes(context, qas), "Invalid InstanceNorm tensor type.");
  MS_CHECK_RET_CODE(CheckGradient(context, context.node.input_grad_ids.front(), y->tensor, "InstanceNorm dY"),
                    "check InstanceNorm dY failed.");
  for (size_t index = 0; index < kInputCount; ++index) {
    const auto id = OutputGradForTensor(context.node, forward->inputs.at(index));
    // dX is always required for backward reachability. Frozen gamma/beta
    // intentionally omit their gradients and optimizer nodes.
    if (index != kInstanceNormInputIndex && id == kInvalidGradTensorId) {
      continue;
    }
    MS_CHECK_TRUE_MSG(id != kInvalidGradTensorId, RET_ERROR, "InstanceNorm requires dX output.");
    const auto *forward_tensor = ForwardTensorOf(context.graph, forward->inputs.at(index));
    MS_CHECK_RET_CODE(CheckGradient(context, id, forward_tensor->tensor,
                                    index == kInstanceNormInputIndex
                                      ? "InstanceNorm dX"
                                      : (index == kGammaIndex ? "InstanceNorm dGamma" : "InstanceNorm dBeta")),
                      "check InstanceNorm output gradient failed.");
  }
  return RET_OK;
}
}  // namespace

int InstanceNormTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  return CheckCommon(context, false);
}

int QasInstanceNormTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  return CheckCommon(context, true);
}

int InstanceNormTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *x = ForwardTensorOf(context.graph, forward.inputs.at(kInstanceNormInputIndex));
  const auto *parameter = reinterpret_cast<const InstanceNormParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "Missing InstanceNorm parameter.");
  MS_CHECK_TRUE_MSG(x != nullptr && x->tensor != nullptr, RET_NULL_PTR, "Missing InstanceNorm input.");
  int batch = 0;
  int channel = 0;
  int inner_size = 0;
  int nhwc = 0;
  MS_CHECK_RET_CODE(ResolveInstanceNormShape(x->tensor, &batch, &channel, &inner_size, &nhwc),
                    "resolve InstanceNorm shape failed.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr =
    context.addresses.GradAddr(OutputGradForTensor(context.node, forward.inputs.at(kInstanceNormInputIndex)));
  const auto dg_addr =
    OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(kGammaIndex)));
  const auto db_addr =
    OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(kBetaIndex)));
  const auto x_addr = context.addresses.ForwardAddr(forward.inputs.at(kInstanceNormInputIndex));
  const auto gamma_addr = context.addresses.ForwardAddr(forward.inputs.at(kGammaIndex));
  MS_CHECK_TRUE_MSG(!x_addr.empty() && !gamma_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "FP32 InstanceNorm backward has an empty generated address.");
  Collect(coder_context, {"nnacl_c/fp32_grad/instance_norm_grad_fp32.h"}, {"instance_norm_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("InstanceNormGradFp32", x_addr, dy_addr, gamma_addr, dx_addr, dg_addr, db_addr, batch, channel,
                    inner_size, FloatLiteral(parameter->epsilon_), nhwc);
  coder_context->AppendCode(code.str());
  return RET_OK;
}

int QasInstanceNormTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *x = ForwardTensorOf(context.graph, forward.inputs.at(kInstanceNormInputIndex));
  const auto *gamma = ForwardTensorOf(context.graph, forward.inputs.at(kGammaIndex));
  const auto *beta = ForwardTensorOf(context.graph, forward.inputs.at(kBetaIndex));
  const auto *y = ForwardTensorOf(context.graph, forward.outputs.front());
  const auto *parameter = reinterpret_cast<const InstanceNormParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "Missing InstanceNorm parameter.");
  MS_CHECK_TRUE_MSG(x != nullptr && x->tensor != nullptr && gamma != nullptr && gamma->tensor != nullptr &&
                      beta != nullptr && beta->tensor != nullptr && y != nullptr && y->tensor != nullptr,
                    RET_NULL_PTR, "Missing QAS InstanceNorm tensor.");
  MS_CHECK_RET_CODE(CheckNormTypes(context, true), "Invalid QAS InstanceNorm quantization.");
  int batch = 0;
  int channel = 0;
  int inner_size = 0;
  int nhwc = 0;
  MS_CHECK_RET_CODE(ResolveInstanceNormShape(x->tensor, &batch, &channel, &inner_size, &nhwc),
                    "resolve QAS InstanceNorm shape failed.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr =
    context.addresses.GradAddr(OutputGradForTensor(context.node, forward.inputs.at(kInstanceNormInputIndex)));
  const auto dg_addr =
    OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(kGammaIndex)));
  const auto db_addr =
    OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(kBetaIndex)));
  const auto x_addr = context.addresses.ForwardAddr(forward.inputs.at(kInstanceNormInputIndex));
  const auto gamma_addr = context.addresses.ForwardAddr(forward.inputs.at(kGammaIndex));
  MS_CHECK_TRUE_MSG(!x_addr.empty() && !gamma_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "QAS InstanceNorm backward has an empty generated address.");
  const auto x_quant = x->tensor->quant_params().front();
  const auto gamma_quant = gamma->tensor->quant_params().front();
  const auto beta_quant = beta->tensor->quant_params().front();
  const auto output_quant = y->tensor->quant_params().front();
  Collect(coder_context, {"nnacl_c/fp32_grad/instance_norm_grad_fp32.h"}, {"instance_norm_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction(
    "InstanceNormGradInt8", x_addr, dy_addr, gamma_addr, dx_addr, dg_addr, db_addr, batch, channel, inner_size,
    FloatLiteral(parameter->epsilon_), nhwc, FloatLiteral(static_cast<float>(x_quant.scale)), x_quant.zeroPoint,
    FloatLiteral(static_cast<float>(gamma_quant.scale)), gamma_quant.zeroPoint,
    FloatLiteral(static_cast<float>(beta_quant.scale)), FloatLiteral(static_cast<float>(output_quant.scale)));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
