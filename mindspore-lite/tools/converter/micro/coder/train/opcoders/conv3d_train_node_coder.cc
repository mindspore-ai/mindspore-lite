/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/conv3d_train_node_coder.h"

#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/conv3d_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/conv3d_train_geom.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kConv3DMinInputCount = 2;
constexpr size_t kConv3DMaxInputCount = 3;
constexpr size_t kConv3DDataInputIndex = 0;
constexpr size_t kConv3DWeightInputIndex = 1;
constexpr size_t kConv3DBiasInputIndex = 2;

int CheckGradTensor(const TrainingGraph &graph, GradTensorId grad_id, const ForwardTensor *forward,
                    const std::string &owner, const std::string &grad_name) {
  if (!(grad_id < graph.grad_tensors.size())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " id is out of range.";
    return RET_ERROR;
  }
  const auto &grad = graph.grad_tensors.at(grad_id);
  if (!(forward != nullptr && forward->tensor != nullptr)) {
    MS_LOG(ERROR) << owner << " " << grad_name << " forward tensor is nullptr.";
    return RET_NULL_PTR;
  }
  if (!(grad.data_type == kNumberTypeFloat32)) {
    MS_LOG(ERROR) << owner << " only supports FP32 " << grad_name << ".";
    return RET_NOT_SUPPORT;
  }
  if (!(grad.shape == forward->tensor->shape())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " shape does not match " << forward->name << ".";
    return RET_NOT_SUPPORT;
  }
  if (!(grad.forward_tensor != nullptr && grad.forward_tensor->Size() == forward->tensor->Size())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " byte size does not match " << forward->name << ".";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int Conv3DTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward forward node or operator coder is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(kConv3DMinInputCount <= forward->inputs.size() && forward->inputs.size() <= kConv3DMaxInputCount &&
        forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward requires data, weight, an optional bias and one output: node="
                  << context.node.name << ", inputs=" << forward->inputs.size()
                  << ", outputs=" << forward->outputs.size();
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward requires exactly one output gradient: " << context.node.name;
    return RET_ERROR;
  }

  const auto x_id = forward->inputs.at(kConv3DDataInputIndex);
  const auto weight_id = forward->inputs.at(kConv3DWeightInputIndex);
  const auto y_id = forward->outputs.front();
  const auto *x = ForwardTensorOf(context.graph, x_id);
  const auto *weight = ForwardTensorOf(context.graph, weight_id);
  const auto *y = ForwardTensorOf(context.graph, y_id);
  MS_CHECK_RET_CODE(CheckFp32Tensor(x, context.node.name), "check Conv3D input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(weight, context.node.name), "check Conv3D weight failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(y, context.node.name), "check Conv3D output failed.");

  // Trainable weights must be const tensors (trainable weights are const on the lite graph
  // and updated by the optimizer at runtime).
  if (!(weight->is_const)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward requires a const weight input: node=" << context.node.name;
    return RET_NOT_SUPPORT;
  }

  const auto x_shape = x->tensor->shape();
  const auto w_shape = weight->tensor->shape();
  const auto y_shape = y->tensor->shape();
  if (!(x_shape.size() == kConv3DTensorRank && w_shape.size() == kConv3DTensorRank &&
        y_shape.size() == kConv3DTensorRank)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward only supports static rank-5 tensors: node=" << context.node.name;
    return RET_NOT_SUPPORT;
  }

  const auto *param = reinterpret_cast<const Conv3DParameter *>(forward->op_coder->get_parameter());
  if (!(param != nullptr)) {
    MS_LOG(ERROR) << "Conv3D parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(param->format == kConv3DFormatNcdhw || param->format == kConv3DFormatNdhwc)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward only supports format 0 (NCDHW) or 1 (NDHWC): node=" << context.node.name
                  << ", format=" << param->format;
    return RET_NOT_SUPPORT;
  }
  for (size_t i = 0; i < kConv3DStrideNum; ++i) {
    if (!(param->strides[i] >= 1)) {
      MS_LOG(ERROR) << "FP32 Conv3D backward requires stride >= 1: node=" << context.node.name << ", strides[" << i
                    << "]=" << param->strides[i];
      return RET_NOT_SUPPORT;
    }
  }
  for (size_t i = 0; i < kConv3DPadNum; ++i) {
    if (!(param->pads[i] >= 0)) {
      MS_LOG(ERROR) << "FP32 Conv3D backward requires pad >= 0: node=" << context.node.name << ", pads[" << i
                    << "]=" << param->pads[i];
      return RET_NOT_SUPPORT;
    }
  }

  Conv3DGeom geom;
  MS_CHECK_RET_CODE(DeriveConv3DGeom(*param, x_shape, w_shape, y_shape, context.node.name, &geom),
                    "derive Conv3D geometry failed.");

  // Optional bias: must be const with shape [OC].
  if (forward->inputs.size() == kConv3DMaxInputCount) {
    const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kConv3DBiasInputIndex));
    MS_CHECK_RET_CODE(CheckFp32Tensor(bias, context.node.name), "check Conv3D bias failed.");
    if (!(bias->is_const)) {
      MS_LOG(ERROR) << "FP32 Conv3D backward requires a const bias input: node=" << context.node.name;
      return RET_NOT_SUPPORT;
    }
    const auto bias_shape = bias->tensor->shape();
    if (!(bias_shape.size() == 1 && bias_shape.at(0) == geom.oc)) {
      MS_LOG(ERROR) << "FP32 Conv3D backward requires bias shape [OC]: node=" << context.node.name
                    << ", bias rank=" << bias_shape.size();
      return RET_NOT_SUPPORT;
    }
  }

  // Each of the three gradients is null-checked independently: any subset may be valid,
  // and only the valid ones get dtype/shape/byte checks.
  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  const auto db_id = forward->inputs.size() == kConv3DMaxInputCount
                       ? OutputGradForTensor(context.node, forward->inputs.at(kConv3DBiasInputIndex))
                       : kInvalidGradTensorId;
  if (!(dx_id != kInvalidGradTensorId || dw_id != kInvalidGradTensorId || db_id != kInvalidGradTensorId)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward requires at least one of dX/dW/dB: " << context.node.name;
    return RET_ERROR;
  }

  MS_CHECK_RET_CODE(CheckGradTensor(context.graph, context.node.input_grad_ids.front(), y, context.node.name, "dY"),
                    "check Conv3D dY failed.");
  if (dx_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dx_id, x, context.node.name, "dX"), "check Conv3D dX failed.");
  }
  if (dw_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dw_id, weight, context.node.name, "dW"),
                      "check Conv3D dW failed.");
  }
  if (db_id != kInvalidGradTensorId) {
    const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kConv3DBiasInputIndex));
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, db_id, bias, context.node.name, "dB"), "check Conv3D dB failed.");
  }
  return RET_OK;
}

int Conv3DTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto x_id = forward.inputs.at(kConv3DDataInputIndex);
  const auto weight_id = forward.inputs.at(kConv3DWeightInputIndex);
  const auto *param = reinterpret_cast<const Conv3DParameter *>(forward.op_coder->get_parameter());
  if (!(param != nullptr)) {
    MS_LOG(ERROR) << "Conv3D parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }

  // Addresses: forward values come from ForwardAddr, gradients from GradAddr /
  // OptionalGradAddr. An optional gradient may legitimately be the literal "NULL" from
  // OptionalGradAddr, so the pointer must not be read, written or zeroed before the check.
  const auto x_addr = context.addresses.ForwardAddr(x_id);
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  const auto dw_addr = OptionalGradAddr(context.addresses, dw_id);

  const bool has_bias = forward.inputs.size() == kConv3DMaxInputCount;
  const auto bias_id = has_bias ? forward.inputs.at(kConv3DBiasInputIndex) : static_cast<TrainTensorId>(0);
  const auto bias_addr = has_bias ? context.addresses.ForwardAddr(bias_id) : std::string("NULL");
  const auto db_id = has_bias ? OutputGradForTensor(context.node, bias_id) : kInvalidGradTensorId;
  const auto db_addr = OptionalGradAddr(context.addresses, db_id);

  if (!(!x_addr.empty() && !weight_addr.empty() && !dy_addr.empty())) {
    MS_LOG(ERROR) << "FP32 Conv3D backward has an empty generated address: " << context.node.name;
    return RET_ERROR;
  }
  if (has_bias) {
    if (!(!bias_addr.empty())) {
      MS_LOG(ERROR) << "FP32 Conv3D backward bias address is empty: " << context.node.name;
      return RET_ERROR;
    }
  }

  const auto *x = ForwardTensorOf(context.graph, x_id);
  if (!(x != nullptr && x->tensor != nullptr)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward input tensor is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const auto x_shape = x->tensor->shape();
  const auto *weight = ForwardTensorOf(context.graph, weight_id);
  const auto y = ForwardTensorOf(context.graph, forward.outputs.front());
  if (!(weight != nullptr && weight->tensor != nullptr && y != nullptr && y->tensor != nullptr)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward weight/output tensor is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const auto w_shape = weight->tensor->shape();
  const auto y_shape = y->tensor->shape();

  Collect(coder_context, {"nnacl_c/fp32_grad/conv3d_grad_fp32.h"}, {"conv3d_grad_fp32.c"});
  nnacl::NNaclFp32Serializer code;
  code << TrainNodeTag(context.node);

  // Arrays are emitted in each layout's native shape; the kernel builds its element-stride
  // table from them.
  const std::string in_shape_name = "conv3d_grad_in_shape";
  const std::string w_shape_name = "conv3d_grad_w_shape";
  const std::string out_shape_name = "conv3d_grad_out_shape";
  const std::string strides_name = "conv3d_grad_strides";
  const std::string pads_name = "conv3d_grad_pads";
  code.CodeArray(in_shape_name, x_shape.data(), static_cast<int>(x_shape.size()));
  code.CodeArray(w_shape_name, w_shape.data(), static_cast<int>(w_shape.size()));
  code.CodeArray(out_shape_name, y_shape.data(), static_cast<int>(y_shape.size()));
  code.CodeArray(strides_name, param->strides, static_cast<int>(kConv3DStrideNum));
  code.CodeArray(pads_name, param->pads, static_cast<int>(kConv3DPadNum));

  if (dx_id != kInvalidGradTensorId) {
    // dX is scatter-added, so it must be zeroed first (matches the kernel write contract).
    code.CodeFunction("memset", dx_addr, "0", x->tensor->Size());
    code.CodeFunctionWithCheck("Conv3DGradInputFp32", dy_addr, weight_addr, dx_addr, in_shape_name, w_shape_name,
                               out_shape_name, strides_name, pads_name, param->format);
  }
  if (dw_id != kInvalidGradTensorId) {
    code.CodeFunctionWithCheck("Conv3DGradFilterFp32", dy_addr, x_addr, dw_addr, in_shape_name, w_shape_name,
                               out_shape_name, strides_name, pads_name, param->format);
  }
  if (db_id != kInvalidGradTensorId) {
    code.CodeFunctionWithCheck("Conv3DGradBiasFp32", dy_addr, db_addr, out_shape_name, param->format);
  }
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
