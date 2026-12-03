/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "tools/converter/micro/coder/train/opcoders/qas_conv3d_train_node_coder.h"

#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/conv3d_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/conv3d_train_geom.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kConv3DMinInputCount = 2;
constexpr size_t kConv3DMaxInputCount = 3;
constexpr size_t kConv3DDataInputIndex = 0;
constexpr size_t kConv3DWeightInputIndex = 1;
constexpr size_t kConv3DBiasInputIndex = 2;
constexpr size_t kPerTensorQuantParamCount = 1;
}  // namespace

int QasConv3DTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr)) {
    MS_LOG(ERROR) << "QAS Conv3D backward forward node or operator coder is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(kConv3DMinInputCount <= forward->inputs.size() && forward->inputs.size() <= kConv3DMaxInputCount &&
        forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "QAS Conv3D backward requires data, weight, an optional bias and one output: node="
                  << context.node.name << ", inputs=" << forward->inputs.size()
                  << ", outputs=" << forward->outputs.size();
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1)) {
    MS_LOG(ERROR) << "QAS Conv3D backward requires exactly one output gradient: " << context.node.name;
    return RET_ERROR;
  }

  const auto x_id = forward->inputs.at(kConv3DDataInputIndex);
  const auto weight_id = forward->inputs.at(kConv3DWeightInputIndex);
  const auto y_id = forward->outputs.front();
  const auto *x = ForwardTensorOf(context.graph, x_id);
  const auto *weight = ForwardTensorOf(context.graph, weight_id);
  const auto *y = ForwardTensorOf(context.graph, y_id);
  MS_CHECK_TRUE_MSG(x != nullptr && weight != nullptr && y != nullptr, RET_NULL_PTR,
                    "QAS Conv3D tensor is nullptr: " << context.node.name);
  if (!(x->tensor->data_type() == kNumberTypeInt8 && weight->tensor->data_type() == kNumberTypeInt8 &&
        y->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Conv3D backward requires INT8 input/weight/output (a non-INT8 tensor means this node "
                     "stayed FP32 and the backward crosses a requant gradient boundary): "
                  << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(x->tensor->shape().size() == kConv3DTensorRank && weight->tensor->shape().size() == kConv3DTensorRank &&
        y->tensor->shape().size() == kConv3DTensorRank)) {
    MS_LOG(ERROR) << "QAS Conv3D backward only supports static rank-5 tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(!x->tensor->quant_params().empty() && !weight->tensor->quant_params().empty() &&
        !y->tensor->quant_params().empty())) {
    MS_LOG(ERROR) << "QAS Conv3D requires quantization parameters: " << context.node.name;
    return RET_ERROR;
  }
  // Per-tensor weight quantization is a hard requirement: the forward kernel consumes one
  // weight scale, so per-channel quant params (never produced for Conv3D today) would make
  // the forward itself wrong. The weight zero point is intentionally unrestricted — the
  // kernel subtracts it explicitly, unlike Conv2DGradInt8 which requires symmetric weights.
  if (!(weight->tensor->quant_params().size() == kPerTensorQuantParamCount)) {
    MS_LOG(ERROR) << "QAS Conv3D requires per-tensor weight quantization: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(weight->tensor->quant_params().front().scale > 0.0)) {
    MS_LOG(ERROR) << "QAS Conv3D weight scale must be positive: " << context.node.name;
    return RET_NOT_SUPPORT;
  }

  const auto *param = reinterpret_cast<const Conv3DParameter *>(forward->op_coder->get_parameter());
  if (!(param != nullptr)) {
    MS_LOG(ERROR) << "Conv3D parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(param->format == kConv3DFormatNcdhw || param->format == kConv3DFormatNdhwc)) {
    MS_LOG(ERROR) << "QAS Conv3D backward only supports format 0 (NCDHW) or 1 (NDHWC): node=" << context.node.name
                  << ", format=" << param->format;
    return RET_NOT_SUPPORT;
  }
  for (size_t i = 0; i < kConv3DStrideNum; ++i) {
    if (!(param->strides[i] >= 1)) {
      MS_LOG(ERROR) << "QAS Conv3D backward requires stride >= 1: node=" << context.node.name << ", strides[" << i
                    << "]=" << param->strides[i];
      return RET_NOT_SUPPORT;
    }
  }
  for (size_t i = 0; i < kConv3DPadNum; ++i) {
    if (!(param->pads[i] >= 0)) {
      MS_LOG(ERROR) << "QAS Conv3D backward requires pad >= 0: node=" << context.node.name << ", pads[" << i
                    << "]=" << param->pads[i];
      return RET_NOT_SUPPORT;
    }
  }
  Conv3DGeom geom;
  MS_CHECK_RET_CODE(
    DeriveConv3DGeom(*param, x->tensor->shape(), weight->tensor->shape(), y->tensor->shape(), context.node.name, &geom),
    "derive Conv3D geometry failed.");

  if (forward->inputs.size() == kConv3DMaxInputCount) {
    const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kConv3DBiasInputIndex));
    MS_CHECK_TRUE_MSG(bias != nullptr && bias->tensor != nullptr, RET_NULL_PTR,
                      "QAS Conv3D bias tensor is nullptr: " << context.node.name);
    if (!(bias->tensor->data_type() == kNumberTypeInt32)) {
      MS_LOG(ERROR) << "QAS Conv3D backward requires an INT32 bias (quantized with s_in*s_w): " << context.node.name;
      return RET_NOT_SUPPORT;
    }
    const auto bias_shape = bias->tensor->shape();
    if (!(bias_shape.size() == 1 && bias_shape.at(0) == geom.oc)) {
      MS_LOG(ERROR) << "QAS Conv3D backward requires bias shape [OC]: node=" << context.node.name;
      return RET_NOT_SUPPORT;
    }
    if (!(!bias->tensor->quant_params().empty())) {
      MS_LOG(ERROR) << "QAS Conv3D bias requires quantization parameters: " << context.node.name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int QasConv3DTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto x_id = forward.inputs.at(kConv3DDataInputIndex);
  const auto weight_id = forward.inputs.at(kConv3DWeightInputIndex);
  const auto y_id = forward.outputs.front();
  const auto *x = context.graph.forward_tensors.at(x_id).tensor;
  const auto *weight = context.graph.forward_tensors.at(weight_id).tensor;
  const auto *y = context.graph.forward_tensors.at(y_id).tensor;
  const auto *param = reinterpret_cast<const Conv3DParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(param != nullptr, RET_NULL_PTR, "Conv3D parameter is nullptr: " << context.node.name);

  const auto input_addr = context.addresses.ForwardAddr(x_id);
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  if (!(!input_addr.empty() && !weight_addr.empty() && !dy_addr.empty())) {
    MS_LOG(ERROR) << "QAS Conv3D backward has an empty generated address: " << context.node.name;
    return RET_ERROR;
  }

  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dw_id = OutputGradForTensor(context.node, weight_id);
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  const auto dw_addr = OptionalGradAddr(context.addresses, dw_id);

  const bool has_bias = forward.inputs.size() == kConv3DMaxInputCount;
  const auto bias_id = has_bias ? forward.inputs.at(kConv3DBiasInputIndex) : static_cast<TrainTensorId>(0);
  const auto db_id = has_bias ? OutputGradForTensor(context.node, bias_id) : kInvalidGradTensorId;
  const auto db_addr = OptionalGradAddr(context.addresses, db_id);

  const float input_scale = static_cast<float>(x->quant_params().front().scale);
  const float weight_scale = static_cast<float>(weight->quant_params().front().scale);
  const float output_scale = static_cast<float>(y->quant_params().front().scale);
  MS_CHECK_TRUE_MSG(input_scale > 0.0f && weight_scale > 0.0f && output_scale > 0.0f, RET_ERROR,
                    "QAS Conv3D scale must be positive: " << context.node.name);

  Collect(coder_context, {"nnacl_c/int8_grad/conv3d_grad_int8.h"}, {"conv3d_grad_int8.c"});
  nnacl::NNaclInt8Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto in_shape_name = "qas_conv3d_in_shape_" + suffix;
  const auto w_shape_name = "qas_conv3d_w_shape_" + suffix;
  const auto out_shape_name = "qas_conv3d_out_shape_" + suffix;
  const auto strides_name = "qas_conv3d_strides_" + suffix;
  const auto pads_name = "qas_conv3d_pads_" + suffix;
  code.CodeArray(in_shape_name, x->shape().data(), static_cast<int>(x->shape().size()));
  code.CodeArray(w_shape_name, weight->shape().data(), static_cast<int>(weight->shape().size()));
  code.CodeArray(out_shape_name, y->shape().data(), static_cast<int>(y->shape().size()));
  code.CodeArray(strides_name, param->strides, static_cast<int>(kConv3DStrideNum));
  code.CodeArray(pads_name, param->pads, static_cast<int>(kConv3DPadNum));
  // Conv3DGradInt8 returns void (like Conv2DGradInt8), so this is a plain call.
  code.CodeFunction("Conv3DGradInt8", dy_addr, input_addr, weight_addr, in_shape_name, w_shape_name, out_shape_name,
                    strides_name, pads_name, param->format, FloatLiteral(input_scale * weight_scale / output_scale),
                    x->quant_params().front().zeroPoint, weight->quant_params().front().zeroPoint, dx_addr, dw_addr,
                    db_addr);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
